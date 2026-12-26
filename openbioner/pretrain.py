#!/usr/bin/env python3
"""
Pre-training script for BERT NER models with progressive entity type exposure.
This script trains a model on random assortments of entity types to make it 
suitable for zero-shot NER through cross-attention with entity type descriptions.
"""
import argparse
import json
import logging
import os
import random
import warnings
import spacy
from pathlib import Path
from collections import defaultdict
from huggingface_hub import login
from dotenv import load_dotenv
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

load_dotenv()
login(token=os.getenv("HF_TOKEN"))
# Install the model using spaCy's CLI programmatically
spacy.cli.download("en_core_web_sm")

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
# Suppress warnings for cleaner output
warnings.simplefilter('ignore')

class PretrainingManager:
    """Manages the pretraining process for BERT NER models."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        self.logger = self._setup_logging()
        
        # Initialize model and trainer
        self.model = None
        self.trainer = None
        
        # Data and tracking
        self.pretraining_plan = []  # List of entity batches planned for entire pretraining
        self.current_step = 0
        self.best_score = None
        
        # Load necessary data
        self._load_base_data()
        self._setup_dev_datasets()
        
        # Create entity type to sentence mapping for balanced sampling
        self._create_entity_sentence_mapping()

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
        
        # Load training data
        self.data_train_pub = read_data_pubmed(self.args.input_path, self.categories)
        self.logger.info(f"Loaded {len(self.data_train_pub)} training samples")
        
        # Get available training types
        self.train_types = get_train_types_pubmed(
            self.data_train_pub, self.categories, []
        )
        self.logger.info(f"Found {len(self.train_types)} entity types in training data")

    def _create_entity_sentence_mapping(self):
        """Create mapping from entity types to sentences containing them."""
        self.logger.info("Creating entity type to sentence mapping for balanced sampling...")
        
        self.entity_to_sentences = defaultdict(list)
        
        for idx, sentence in enumerate(self.data_train_pub):
            token_labels = [
                token.type[2:] if token.type_id != 0 else "NEG" 
                for token in sentence
            ]
            
            # Get unique entity types in this sentence (excluding NEG)
            unique_entities = set(token_labels) - {"NEG"}
            
            # Add this sentence to each entity type's list
            for entity_type in unique_entities:
                if entity_type in self.train_types:
                    self.entity_to_sentences[entity_type].append(idx)
        
        # Log statistics
        entity_counts = {entity: len(sentences) for entity, sentences in self.entity_to_sentences.items()}
        self.logger.info(f"Entity type statistics:")
        for entity, count in sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            self.logger.info(f"  {entity}: {count} sentences")
        
        self.logger.info(f"Total entity types with sentences: {len(self.entity_to_sentences)}")

    def _setup_dev_datasets(self):
        """Set up development datasets for evaluation."""
        self.logger.info("Setting up development datasets...")
        
        dev_dataset_paths = self.args.dev_dataset_paths
        
        self.dev_datasets = []
        for dataset_path in dev_dataset_paths:
            dataset_name = Path(dataset_path).name
            self.logger.info(f"Preparing dev dataset for {dataset_name}")
            
            try:
                # Load dataset based on type
                # if "medmentions" in dataset_name.lower():
                #     from datasets import load_dataset
                #     data_dev = load_dataset("alecocc/MedMentions-ZS", split="test")
                #     dataset_name = "MedMentions-Rare"
                # else:
                data_dev = read_data_iob(dataset_path, 'test')
                
                self.logger.info(f"Loaded {len(data_dev)} dev samples for {dataset_name}")
                
                # Get entity descriptions for this dataset
                entity_labels_dev, entity_descriptions_dev = get_entity_descriptions_negative(
                    self.args.entity_descriptions_mode,
                    dataset_name, 
                    "test",
                    filter_classes=True,
                    entity_description_path="data/descriptions"
                )
                
                # Create dataset object
                dev_dataset = EntityRecognitionMultiClassDataset(
                    self.args, 'dev', data_dev, entity_labels_dev, entity_descriptions_dev, remove_negatives=self.args.remove_neg_eval
                )
                
                self.dev_datasets.append(dev_dataset)
                self.logger.info(f"Successfully prepared {dataset_name} dev dataset")
                
            except Exception as e:
                self.logger.warning(f"Failed to load dev dataset {dataset_name}: {e}")
                continue
        
        self.logger.info(f"Successfully loaded {len(self.dev_datasets)} dev datasets")

    def _create_pretraining_plan(self):
        """Create a complete plan for all pretraining steps with data size estimates."""
        self.logger.info("Creating pretraining plan...")
        
        plan_file = f"{self.args.checkpoint}_pretraining_plan.json"
        
        # Try to load existing plan
        if os.path.exists(plan_file):
            self.logger.info("Loading existing pretraining plan...")
            with open(plan_file, 'r') as f:
                plan_data = json.load(f)
                self.pretraining_plan = plan_data['plan']
                self.current_step = plan_data.get('current_step', 0)
            self.logger.info(f"Loaded plan with {len(self.pretraining_plan)} steps, current step: {self.current_step}")
            return
        
        # Create new plan
        self.logger.info("Creating new pretraining plan...")
        remaining_types = list(self.train_types)
        random.shuffle(remaining_types)  # Randomize order
        
        plan = []
        step = 0
        
        while remaining_types:
            step += 1
            
            # Get entity batch for this step
            entity_descriptions_splits_train = get_train_labels_and_descriptions_pubmed(
                remaining_types, 
                create_entity_descriptions_splits_pubmed('train'), 
                self.description_dict, 
                True, 
                self.args.min_sample_class, 
                self.args.max_sample_class
            )
            
            entity_labels = entity_descriptions_splits_train['train']['labels']
            entity_descriptions = entity_descriptions_splits_train['train']['descriptions']
            
            # Estimate training data size for this batch using balanced sampling
            estimated_samples = self._estimate_balanced_training_samples(entity_labels)
            estimated_batches = max(1, estimated_samples // self.args.batch)
            
            # Add to plan
            step_info = {
                'step': step,
                'entity_labels': entity_labels,
                'entity_descriptions': entity_descriptions,
                'estimated_samples': estimated_samples,
                'estimated_batches': estimated_batches,
                'estimated_training_steps': estimated_batches * self.args.epochs // getattr(self.args, 'gradient_accumulation_steps', 4)
            }
            plan.append(step_info)
            
            # Remove processed types
            remaining_types = [t for t in remaining_types if t not in entity_labels]
            
            self.logger.info(f"Plan step {step}: {len(entity_labels)} entity types, ~{estimated_samples} samples, ~{step_info['estimated_training_steps']} training steps")
        
        self.pretraining_plan = plan
        self.current_step = 0
        
        # Calculate total training steps
        total_training_steps = sum(step['estimated_training_steps'] for step in plan)
        
        # Save plan
        plan_data = {
            'plan': plan,
            'current_step': 0,
            'total_steps': len(plan),
            'total_training_steps': total_training_steps,
            'created_at': str(torch.cuda.current_device() if torch.cuda.is_available() else 'cpu')
        }
        
        with open(plan_file, 'w') as f:
            json.dump(plan_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Created pretraining plan with {len(plan)} steps, total ~{total_training_steps} training steps")
        self.logger.info(f"Plan saved to {plan_file}")

    def _estimate_balanced_training_samples(self, entity_labels, max_per_entity=1000):
        """Estimate training samples using balanced sampling with per-entity limits."""
        selected_sentence_indices = set()
        
        for entity_label in entity_labels:
            if entity_label not in self.entity_to_sentences:
                continue
            
            # Get sentences for this entity type
            entity_sentences = self.entity_to_sentences[entity_label]
            
            # Limit to max_per_entity sentences for this entity type
            if len(entity_sentences) > max_per_entity:
                entity_sentences = random.sample(entity_sentences, max_per_entity)
            
            # Add to selected sentences
            selected_sentence_indices.update(entity_sentences)
        
        # Filter for sentences that contain multiple target entity types (original condition)
        final_count = 0
        for idx in selected_sentence_indices:
            sentence = self.data_train_pub[idx]
            token_labels = [
                token.type[2:] if token.type_id != 0 else "NEG" 
                for token in sentence
            ]
            
            # Include sentence if it contains multiple target entity types
            if len(set(token_labels).intersection(set(entity_labels))) > 1:
                final_count += 1
        
        self.logger.info(f"Balanced sampling for {len(entity_labels)} entities: {final_count} sentences selected")
        return final_count

    def _initialize_model_and_trainer(self):
        """Initialize the model and trainer."""
        if self.model is None:
            self.logger.info("Initializing model...")
            self.model = load_bert_model(self.args, 1)
        
        if self.trainer is None:
            self.logger.info("Initializing trainer...")
            self.trainer = NERTrainer(self.args, self.model, self.device)

    def _setup_optimizer_and_scheduler(self):
        """Set up optimizer and scheduler using the pretraining plan."""
        self.logger.info("Setting up optimizer and scheduler based on pretraining plan...")
        
        # Calculate total training steps from plan
        total_training_steps = sum(step['estimated_training_steps'] for step in self.pretraining_plan)
        self.logger.info(f"Total planned training steps: {total_training_steps}")
        
        # Set up optimizer and scheduler using trainer
        if not self.args.warmup_steps:
            self.args.warmup_steps = int(0.1 * total_training_steps)
        self.trainer.setup_optimizer_and_scheduler(total_training_steps)

    def _get_current_step_info(self):
        """Get information for the current pretraining step."""
        if self.current_step >= len(self.pretraining_plan):
            return None
        return self.pretraining_plan[self.current_step]

    def _prepare_balanced_training_data(self, entity_labels, max_per_entity=1000):
        """Prepare training data using balanced sampling with per-entity limits."""
        self.logger.info(f"Preparing balanced training data for {len(entity_labels)} entity types...")
        
        selected_sentence_indices = set()
        entity_usage_stats = {}
        
        # First, collect sentences for each entity type with limits
        for entity_label in entity_labels:
            if entity_label not in self.entity_to_sentences:
                self.logger.warning(f"No sentences found for entity type: {entity_label}")
                entity_usage_stats[entity_label] = 0
                continue
            
            # Get sentences for this entity type
            entity_sentences = self.entity_to_sentences[entity_label]
            
            # Limit to max_per_entity sentences for this entity type
            if len(entity_sentences) > max_per_entity:
                entity_sentences = random.sample(entity_sentences, max_per_entity)
                entity_usage_stats[entity_label] = max_per_entity
            else:
                entity_usage_stats[entity_label] = len(entity_sentences)
            
            # Add to selected sentences
            selected_sentence_indices.update(entity_sentences)
        
        # Log per-entity statistics
        self.logger.info("Per-entity usage statistics:")
        for entity, count in sorted(entity_usage_stats.items(), key=lambda x: x[1], reverse=True):
            self.logger.info(f"  {entity}: {count} sentences")
        
        # Now filter for sentences that contain multiple target entity types
        data_train = []
        for idx in selected_sentence_indices:
            sentence = self.data_train_pub[idx]
            token_labels = [
                token.type[2:] if token.type_id != 0 else "NEG" 
                for token in sentence
            ]
            
            # Include sentence if it contains multiple target entity types
            target_entities_in_sentence = set(token_labels).intersection(set(entity_labels))
            if len(target_entities_in_sentence) > 1:
                data_train.append(sentence)
        
        self.logger.info(f"Selected {len(data_train)} training sentences after filtering")
        
        # Additional safety limit (keep original 50k upper bound)
        if len(data_train) >= 50000:
            data_train = random.sample(data_train, 50000)
            self.logger.info("Limited to 50k sentences due to upper bound")
        
        return data_train

    def _create_training_setup(self, data_train, entity_labels, entity_descriptions):
        """Create training dataset and data loader."""
        # Create dataset
        train_dataset = EntityRecognitionMultiClassDataset(
            self.args, 'train', data_train, entity_labels, entity_descriptions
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
                self.logger.info(f"F1 micro: {evaluator.scores_chunk['overall']['f1_micro']:.4f}")
                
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

    def _save_checkpoint(self, suffix=""):
        """Save a complete checkpoint using trainer's checkpoint method."""
        checkpoint_path = Path(self.args.output_dir) / f"{self.args.checkpoint}{suffix}_checkpoint"
        self.trainer.save_checkpoint(
            checkpoint_path, 
            epoch=self.current_step, 
            is_best=(suffix == "_best")
        )
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")

    def _update_plan_progress(self):
        """Update the pretraining plan with current progress."""
        plan_file = f"{self.args.checkpoint}_pretraining_plan.json"
        if os.path.exists(plan_file):
            with open(plan_file, 'r') as f:
                plan_data = json.load(f)
            
            plan_data['current_step'] = self.current_step
            
            with open(plan_file, 'w') as f:
                json.dump(plan_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Updated plan progress: step {self.current_step}/{len(self.pretraining_plan)}")

    def _save_processed_labels(self, entity_labels):
        """Save processed labels for tracking (backwards compatibility)."""
        with open(self.args.extracted_labels_filename, 'a') as f:
            for label in entity_labels:
                f.write(f"{label}\n")
            f.write(f"# Step {self.current_step} completed\n")

    def _log_results(self, avg_f1, step_info):
        """Log training results."""
        results_file = f"f1_scores_pretrain_{self.args.checkpoint}.jsonl"
        result_dict = {
            "pretrain_step": self.current_step,
            "entity_count": len(step_info['entity_labels']),
            "estimated_samples": step_info['estimated_samples'],
            "estimated_batches": step_info['estimated_batches'],
            "f1_micro": round(avg_f1, 4)
        }
        
        with open(results_file, "a") as f:
            json.dump(result_dict, f, ensure_ascii=False)
            f.write("\n")
        
        self.logger.info(f"Results logged to {results_file}")

    def run_pretraining(self):
        """Run the complete pretraining process."""
        self.logger.info("Starting pretraining process...")
        
        # Create or load pretraining plan
        self._create_pretraining_plan()
        
        # Initialize components
        self._initialize_model_and_trainer()
        
        # Set up optimizer and scheduler ONCE using the complete plan
        self._setup_optimizer_and_scheduler()
        
        # Set random seed for reproducibility
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        random.seed(self.args.seed)
        
        # Execute pretraining plan
        while self.current_step < len(self.pretraining_plan):
            step_info = self._get_current_step_info()
            if step_info is None:
                break
            
            self.current_step += 1
            self.logger.info(f"=== Pretraining Step {self.current_step}/{len(self.pretraining_plan)} ===")
            self.logger.info(f"Processing {len(step_info['entity_labels'])} entity types: {step_info['entity_labels']}")
            self.logger.info(f"Estimated samples: {step_info['estimated_samples']}, batches: {step_info['estimated_batches']}")
            
            # Prepare training data using balanced sampling
            data_train = self._prepare_balanced_training_data(step_info['entity_labels'], max_per_entity=1000)
            
            if len(data_train) == 0:
                self.logger.warning("No training data found for current entity batch. Skipping...")
                continue
            
            # Verify estimate accuracy
            actual_samples = len(data_train)
            if abs(actual_samples - step_info['estimated_samples']) > 1000:
                self.logger.warning(f"Sample count mismatch: estimated {step_info['estimated_samples']}, actual {actual_samples}")
            
            # Set up training
            train_dataloader, train_processor, train_dataset = self._create_training_setup(
                data_train, step_info['entity_labels'], step_info['entity_descriptions']
            )
            
            # Training using trainer's methods
            self.logger.info(f"Starting training for {self.args.epochs} epochs...")
            try:
                # Use trainer's training method
                epoch_losses = self.trainer.train_with_resumption(
                    train_dataloader=train_dataloader,
                    num_epochs=self.args.epochs,
                    gradient_accumulation_steps=getattr(self.args, 'gradient_accumulation_steps', 4),
                    save_every_n_epochs=getattr(self.args, 'save_every_n_epochs', 5),
                    checkpoint_path=None
                )
                
                avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                self.logger.info(f"Training completed with average loss: {avg_loss:.5f}")
                
            except KeyboardInterrupt:
                self.logger.info("Training interrupted by user")
                self._save_checkpoint("_interrupted")
                self._update_plan_progress()
                raise
            except Exception as e:
                self.logger.error(f"Training failed: {e}")
                self._save_checkpoint("_failed")
                self._update_plan_progress()
                raise
            
            # Save model after training
            self._save_model()
            self._save_checkpoint()
            
            # Validate model
            f1_scores, avg_f1 = self._validate_model()
            
            # Update scheduler if using plateau scheduler
            self.trainer.update_scheduler_on_metric(avg_f1)
            
            # Save best model if improved
            if self.best_score is None or avg_f1 > self.best_score:
                self.best_score = avg_f1
                self.logger.info(f"New best score: {self.best_score:.4f}!")
                self._save_model("_best")
                self._save_checkpoint("_best")
            
            # Log results and update progress
            self._log_results(avg_f1, step_info)
            self._save_processed_labels(step_info['entity_labels'])
            self._update_plan_progress()
            
            # Print model info periodically
            if self.current_step % 5 == 0:
                model_info = self.trainer.get_model_info()
                self.logger.info(f"Model info: {model_info}")
        
        self.logger.info("Pretraining process completed successfully!")
        
        # Final summary
        self.logger.info(f"Completed {len(self.pretraining_plan)} pretraining steps")
        if self.best_score is not None:
            self.logger.info(f"Best validation score achieved: {self.best_score:.4f}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='BERT NER Pretraining with Progressive Entity Exposure')
    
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
    parser.add_argument(
        "--dev_dataset_paths",
        nargs="+",
        default=[
            # "data/dataset_dev/ncbi",
            # "data/dataset_dev/bc2gm", 
            # "data/dataset_dev/bc5cdr",
            # "data/dataset_dev/bc4chemd",
            # "data/dataset_dev/JNLPBA",
            # "data/dataset_dev/MedMentions-Rare",
            # "data/dataset_dev/JNLPBA-Rare",
            "data/dataset_dev_phi/pii-masking-300k-IOB-med",
            "data/dataset_dev_phi/pii-masking-400k-IOB-med",
            "data/dataset_dev_phi/physionet-deid-i2b2-2014"
        ],
        help=(
            "Paths to the development datasets. "
            "You can supply multiple paths separated by spaces. "
            "Defaults to the two phi dev sets."
        ),
    )
    
    # Logging and output
    parser.add_argument('--log_filename', type=str, default="pretrain.log",
                       help="Log file name")
    parser.add_argument('--extracted_labels_filename', type=str, default="extracted_labels.txt",
                       help="File to track extracted labels")
    parser.add_argument('--output_dir', type=str, default="./out/models",
                       help="Output directory for models")
    parser.add_argument('--checkpoint', type=str, default="checkpoint",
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
    # tambahan
    parser.add_argument(
        '--backbone',
        type=str,
        choices=[
            'bertweet',
            'crisistransformer',
            'crisisbert'
        ],
        default='bertweet',
        help='Select one backbone for Cross-Encoder'
    )
    # -----------------------------------------------------------------------------------------
    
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
    parser.add_argument('--epochs', type=int, default=2, help="Number of epochs per step")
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
    
    # Create pretraining manager and run
    manager = PretrainingManager(args)
    manager.run_pretraining()


if __name__ == '__main__':
    main()