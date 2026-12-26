#!/usr/bin/env python3
"""
Supervised Fine-tuning script for BERT NER models.
This script fine-tunes a model on a given dataset with early stopping based on F1 micro score.
"""
import argparse
import json
import logging
import os
import random
import warnings
import spacy
from pathlib import Path
import nltk
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

# Local imports
from openbioner.trainer import NERTrainer
from openbioner.utils.evaluation_before import evaluator_tagger
from openbioner.dataloaders.dataloader import EntityRecognitionMultiClassDataset
from openbioner.utils.utils import (
    read_data_pubmed,
    get_categories,
    get_descriptions,
    get_train_labels_and_descriptions_pubmed,
    create_entity_descriptions_splits_pubmed,
    get_train_types_pubmed
)
from openbioner.models.entity_descriptions import get_entity_descriptions_negative
from openbioner.models.transformers_ner import load_bert_model
from openbioner.dataloaders.batch_processor import BatchProcessor
from openbioner.utils.readers import read_data_medmentions, read_data_iob

# Install the model using spaCy's CLI programmatically
spacy.cli.download("en_core_web_sm")

# Download required NLTK data
nltk.download('punkt', quiet=True)

# Suppress warnings for cleaner output
warnings.simplefilter('ignore')


class SupervisedFinetuner:
    """Manages the supervised fine-tuning process for BERT NER models."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        self.logger = self._setup_logging()
        
        # Initialize model and trainer
        self.model = None
        self.trainer = None
        
        # Early stopping tracking
        self.best_f1 = 0.0
        self.patience_counter = 0
        self.early_stopping_patience = 3
        
        # Load necessary data
        self._load_base_data()
        self._setup_dev_datasets()
        
    def _setup_logging(self):
        """Set up logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            datefmt="%m/%d/%Y %H:%M:%S",
            format="[%(asctime)s] {%(filename)s:%(lineno)d} %(levelname)s - %(message)s",
            filename=self.args.log_filename,
            filemode='w'
        )
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.StreamHandler())
        return logger
        
    def _load_base_data(self):
        """Load base training data and metadata."""
        self.logger.info("Loading base data...")
        
        # Load descriptions and categories
        self.description_dict = get_descriptions(self.args.description_path)
        self.categories = get_categories(self.args.category_path)
        print(self.categories)
        
        # Load training data
        self.data_train = read_data_pubmed(self.args.input_path, self.categories)
        self.logger.info(f"Loaded {len(self.data_train)} training samples")
        
        # Get available training types
        self.train_types = get_train_types_pubmed(
            self.data_train, self.categories, []
        )
        self.logger.info(f"Found {len(self.train_types)} entity types in training data")
        
        # Get entity labels and descriptions for all training types
        entity_descriptions_splits_train = get_train_labels_and_descriptions_pubmed(
            self.train_types, 
            create_entity_descriptions_splits_pubmed('train'), 
            self.description_dict, 
            True, 
            self.args.min_sample_class, 
            self.args.max_sample_class
        )
        
        self.entity_labels = entity_descriptions_splits_train['train']['labels']
        self.entity_descriptions = entity_descriptions_splits_train['train']['descriptions']
        
        self.logger.info(f"Using {len(self.entity_labels)} entity types for training")
        
    def _setup_dev_datasets(self):
        """Set up development datasets for evaluation."""
        self.logger.info("Setting up development datasets...")
        
        dev_dataset_paths = [
            "data/dataset_dev/ncbi",
            "data/dataset_dev/bc2gm", 
            "data/dataset_dev/bc5cdr",
            "data/dataset_dev/bc4chemd",
            "data/dataset_dev/JNLPBA",
            "data/dataset_dev/MedMentions-Rare",
            "data/dataset_dev/JNLPBA-Rare",
        ]
        
        self.dev_datasets = []
        for dataset_path in dev_dataset_paths:
            dataset_name = Path(dataset_path).name
            self.logger.info(f"Preparing dev dataset for {dataset_name}")
            
            try:
                data_dev = read_data_iob(dataset_path, 'test')
                self.logger.info(f"Loaded {len(data_dev)} dev samples for {dataset_name}")
                
                # Get entity descriptions for this dataset
                entity_labels_dev, entity_descriptions_dev = get_entity_descriptions_negative(
                    self.args.entity_descriptions_mode,
                    dataset_name, 
                    "test",
                    filter_classes=True,
                    entity_description_path="data/descriptions",
                    setting=self.args.setting
                )
                
                # Create dataset object
                dev_dataset = EntityRecognitionMultiClassDataset(
                    self.args, 'dev', data_dev, entity_labels_dev, entity_descriptions_dev, 
                    remove_negatives=self.args.remove_neg_eval
                )
                
                self.dev_datasets.append(dev_dataset)
                self.logger.info(f"Successfully prepared {dataset_name} dev dataset")
                
            except Exception as e:
                self.logger.warning(f"Failed to load dev dataset {dataset_name}: {e}")
                continue
        
        self.logger.info(f"Successfully loaded {len(self.dev_datasets)} dev datasets")
        
    def _initialize_model_and_trainer(self):
        """Initialize the model and trainer."""
        if self.model is None:
            self.logger.info("Initializing model...")
            self.model = load_bert_model(self.args, 1)
        
        if self.trainer is None:
            self.logger.info("Initializing trainer...")
            self.trainer = NERTrainer(self.args, self.model, self.device)
            
    def _setup_optimizer_and_scheduler(self, total_training_steps):
        """Set up optimizer and scheduler."""
        self.logger.info(f"Setting up optimizer and scheduler for {total_training_steps} training steps...")
        self.trainer.setup_optimizer_and_scheduler(total_training_steps)
        
    def _create_training_setup(self):
        """Create training dataset and data loader."""
        # Apply data limit if specified
        data_train = self.data_train
        if self.args.limit is not None:
            data_train = data_train[:self.args.limit]
            self.logger.info(f"Limited training data to {len(data_train)} samples")
        
        # Create dataset
        train_dataset = EntityRecognitionMultiClassDataset(
            self.args, 'train', data_train, self.entity_labels, self.entity_descriptions
        )
        
        # Create processor and data loader
        train_processor = BatchProcessor(
            args=self.args, model=self.model, dataset=train_dataset
        )
        
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=self.args.batch,
            collate_fn=train_processor.collator
        )
        
        # Set up trainer with datasets and processors
        self.trainer.set_datasets(
            train_dataset=train_dataset,
            train_processor=train_processor
        )
        
        return train_dataloader, train_processor, train_dataset
        
    def _validate_model(self):
        """Validate the model on all dev datasets."""
        self.logger.info("Starting validation...")
        
        f1_scores = []
        
        for dev_dataset in self.dev_datasets:
            self.logger.info(f"Samples dev set: {len(dev_dataset)}")
            try:
                # Create dev processor
                dev_processor = BatchProcessor(
                    args=self.args, model=self.model, dataset=dev_dataset
                )
                
                # Run prediction using trainer
                labels, preds, preds_prob, _ = self.trainer.predict(
                    dataset=dev_dataset, processor=dev_processor
                )
                
                # Evaluate results
                entity_labels_dev = dev_dataset.entity_labels
                sep_indices = [f.sep_index for f in dev_dataset.features]
                texts = ([f.text_list[0] for f in dev_dataset.features] 
                        if self.args.model == 'transformer' else None)
                
                evaluator = evaluator_tagger(
                    self.args, labels, preds, entity_labels_dev, 
                    sep_indices, texts, save_results=True
                )
                
                f1_scores.append(evaluator.scores_chunk['overall']['f1_micro'])
                
            except Exception as e:
                self.logger.warning(f"Validation failed for one dataset: {e}")
                continue
        
        avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
        self.logger.info(f"Average F1 (micro): {avg_f1:.4f}")
        return f1_scores, avg_f1
        
    def _save_model(self, suffix=""):
        """Save the current model using trainer's save method."""
        save_path = Path(self.args.output_dir) / f"{self.args.checkpoint}{suffix}"
        self.trainer.save_model(save_path)
        self.logger.info(f"Model saved to {save_path}")
        
    def _save_checkpoint(self, epoch, suffix=""):
        """Save a complete checkpoint using trainer's checkpoint method."""
        checkpoint_path = Path(self.args.output_dir) / f"{self.args.checkpoint}{suffix}_checkpoint"
        self.trainer.save_checkpoint(
            checkpoint_path, 
            epoch=epoch, 
            is_best=(suffix == "_best")
        )
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")
        
    def _check_early_stopping(self, current_f1):
        """Check if early stopping criteria is met."""
        if current_f1 > self.best_f1:
            self.best_f1 = current_f1
            self.patience_counter = 0
            self.logger.info(f"New best F1 score: {self.best_f1:.4f}")
            return False, True  # Continue training, is_best
        else:
            self.patience_counter += 1
            self.logger.info(f"F1 did not improve. Patience: {self.patience_counter}/{self.early_stopping_patience}")
            
            if self.patience_counter >= self.early_stopping_patience:
                self.logger.info("Early stopping triggered!")
                return True, False  # Stop training, not_best
            return False, False  # Continue training, not_best
            
    def _log_results(self, epoch, avg_f1, avg_loss):
        """Log training results."""
        results_file = f"f1_scores_sft_{self.args.checkpoint}.jsonl"
        result_dict = {
            "epoch": epoch,
            "f1_micro": round(avg_f1, 4),
            "avg_loss": round(avg_loss, 5)
        }
        
        with open(results_file, "a") as f:
            json.dump(result_dict, f, ensure_ascii=False)
            f.write("\n")
        
        self.logger.info(f"Results logged to {results_file}")
        
    def run_finetuning(self):
        """Run the supervised fine-tuning process."""
        self.logger.info("Starting supervised fine-tuning process...")
        
        # Set random seed for reproducibility
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        random.seed(self.args.seed)
        
        # Initialize components
        self._initialize_model_and_trainer()
        
        # Create training setup
        train_dataloader, train_processor, train_dataset = self._create_training_setup()
        
        # Calculate total training steps
        total_batches = len(train_dataloader)
        gradient_accumulation_steps = getattr(self.args, 'gradient_accumulation_steps', 4)
        total_training_steps = (total_batches * self.args.epochs) // gradient_accumulation_steps
        
        # Set up optimizer and scheduler
        self._setup_optimizer_and_scheduler(total_training_steps)
        
        self.logger.info(f"Training setup complete:")
        self.logger.info(f"  Training samples: {len(train_dataset)}")
        self.logger.info(f"  Batches per epoch: {total_batches}")
        self.logger.info(f"  Total epochs: {self.args.epochs}")
        self.logger.info(f"  Total training steps: {total_training_steps}")
        self.logger.info(f"  Early stopping patience: {self.early_stopping_patience}")
        
        # Training loop with early stopping
        try:
            for epoch in range(self.args.epochs):
                self.logger.info(f"=== Epoch {epoch + 1}/{self.args.epochs} ===")
                
                # Train for one epoch
                epoch_loss = self.trainer.train_epoch(
                    epoch=epoch,
                    train_dataloader=train_dataloader,
                    gradient_accumulation_steps=gradient_accumulation_steps
                )
                
                self.logger.info(f"Epoch {epoch + 1} completed with average loss: {epoch_loss:.5f}")
                
                # Validate model
                f1_scores, avg_f1 = self._validate_model()
                
                # Update scheduler if using plateau scheduler
                self.trainer.update_scheduler_on_metric(avg_f1)
                
                # Check early stopping
                should_stop, is_best = self._check_early_stopping(avg_f1)
                
                # Save model if best
                if is_best:
                    self._save_model("_best")
                    self._save_checkpoint(epoch + 1, "_best")
                
                # Save regular checkpoint
                self._save_model()
                self._save_checkpoint(epoch + 1)
                
                # Log results
                self._log_results(epoch + 1, avg_f1, epoch_loss)
                
                # Early stopping check
                if should_stop:
                    self.logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
                    
        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
            self._save_checkpoint(epoch + 1, "_interrupted")
            raise
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            self._save_checkpoint(epoch + 1, "_failed")
            raise
        
        self.logger.info("Fine-tuning process completed successfully!")
        self.logger.info(f"Best F1 score achieved: {self.best_f1:.4f}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='BERT NER Supervised Fine-tuning')
    
    # General settings
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    parser.add_argument('--mode', type=str, default="tagger_multiclass_filtered_classes", 
                       help="Training mode")
    parser.add_argument('--dataset', type=str, default="pubmed", help="Dataset name")
    parser.add_argument('--limit', type=int, default=None, help="Dataset limit")
    
    # Data paths
    parser.add_argument('--input_path', type=str, 
                       default="data/pile_ner_biomed.csv",
                       help="Path to training data")
    parser.add_argument('--description_path', type=str,
                       default="data/pile_ner_biomed_descriptions.json",
                       help="Path to entity descriptions")
    parser.add_argument('--category_path', type=str,
                       default="data/cat_index_pile_ner_biomed.json",
                       help="Path to entity categories")
    
    # Logging and output
    parser.add_argument('--log_filename', type=str, default="sft.log",
                       help="Log file name")
    parser.add_argument('--output_dir', type=str, default="./out/models",
                       help="Output directory for models")
    parser.add_argument('--checkpoint', type=str, default="sft_checkpoint",
                       help="Checkpoint name")
    
    # Entity sampling
    parser.add_argument('--entity_descriptions_mode', default='annotation_guidelines',
                       help="Entity description mode")
    parser.add_argument('--min_sample_class', type=int, default=12,
                       help="Minimum sample classes per batch")
    parser.add_argument('--max_sample_class', type=int, default=25,
                       help="Maximum sample classes per batch")
    
    # Model settings
    parser.add_argument('--model', type=str, default="transformer", help="Model type")
    parser.add_argument('--model_id', type=str, default="dmis-lab/biobert-base-cased-v1.1",
                       help="HuggingFace model ID")
    parser.add_argument('--model_type', type=str, default="BertTaggerMultiClass",
                       help="Specific model class")
    parser.add_argument('--setting', type=str, help="Select fine-tune mode (zero-shot or supervised)", default="supervised")

    
    # Training hyperparameters
    parser.add_argument('--max_description_length', type=int, default=150,
                       help="Maximum description length")
    parser.add_argument('--max_sequence_length', type=int, default=300,
                       help="Maximum sequence length")
    parser.add_argument('--mask_entity', action="store_true",
                       help="Mask entities in text")
    parser.add_argument('--mask_probability', type=float, default=0.7,
                       help="Entity masking probability")
    parser.add_argument('--mask_entity_partially', type=bool, default=True,
                       help="Partially mask entities")
    parser.add_argument("--only_keep_relevant_classes", action="store_true",
                        help="Mask the entity in the text to assist generalization")
    
    # Optimization settings
    parser.add_argument('--lr', type=float, default=4e-6, help="Learning rate")
    parser.add_argument('--learning_rate', type=float, default=4e-6, help="Learning rate (alias)")
    parser.add_argument('--epochs', type=int, default=20, help="Maximum number of epochs")
    parser.add_argument('--batch', type=int, default=8, help="Batch size")
    parser.add_argument('--per_gpu_eval_batch_size', type=int, default=64,
                       help="Evaluation batch size")
    parser.add_argument('--linear_dropout', type=float, default=0.5,
                       help="Linear layer dropout")
    parser.add_argument('--linear_units_symbol', type=int, default=100,
                       help="Linear layer units")
    
    # Optimizer and scheduler settings
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help="Weight decay for AdamW")
    parser.add_argument('--adam_epsilon', type=float, default=1e-8,
                       help="Adam epsilon")
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help="Maximum gradient norm")
    parser.add_argument('--scheduler', type=str, default='linear_scheduler',
                       choices=['linear_scheduler', 'plateau_scheduler', 'none'],
                       help="Learning rate scheduler type")
    parser.add_argument('--warmup_steps', type=int, default=None,
                       help="Number of warmup steps (auto-calculated if None)")
    parser.add_argument('--scheduler_patience', type=int, default=5,
                       help="Patience for plateau scheduler")
    parser.add_argument('--scheduler_factor', type=float, default=0.5,
                       help="Factor for plateau scheduler")
    
    # Training control
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                       help="Gradient accumulation steps")
    parser.add_argument('--save_every_n_epochs', type=int, default=5,
                       help="Save checkpoint every N epochs")
    parser.add_argument('--no_cuda', action="store_true",
                       help="Disable CUDA")
    parser.add_argument('--remove_neg_eval', type=bool, default=False,
                       help="Whether to remove samples without any positive labels (e.g. all 'O') during evaluation.")
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create fine-tuning manager and run
    finetuner = SupervisedFinetuner(args)
    finetuner.run_finetuning()


if __name__ == '__main__':
    main()