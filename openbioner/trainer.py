import logging
import timeit
import torch
import os
from torch.utils.data import DataLoader, SequentialSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from pathlib import Path

logger = logging.getLogger(__name__)


class NERTrainer:
    """
    High-quality trainer class for BERT NER models with zero-shot capabilities
    through cross-attention with entity type descriptions.
    """
    
    def __init__(self, args, model, device, tokenizer=None):
        """
        Initialize the trainer.
        
        Args:
            args: Training arguments/configuration
            model: The BERT NER model to train
            device: PyTorch device (cuda/cpu)
            tokenizer: Model tokenizer (optional)
        """
        self.args = args
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_score = None
        
        # Optimizer and scheduler (will be initialized when needed)
        self.optimizer = None
        self.scheduler = None
        
        # Will be set when loading datasets
        self.train_dataset = None
        self.dev_dataset = None
        self.train_processor = None
        self.dev_processor = None
        
    def setup_optimizer_and_scheduler(self, total_training_steps):
        """
        Set up optimizer and learning rate scheduler with modern best practices.
        
        Args:
            total_training_steps: Total number of training steps for scheduler
        """
        # Set up parameter groups for weight decay
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": getattr(self.args, 'weight_decay', 0.01),
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)], 
                "weight_decay": 0.0
            },
        ]

        # Initialize AdamW optimizer
        learning_rate = getattr(self.args, 'lr', getattr(self.args, 'learning_rate', 2e-5))
        adam_epsilon = getattr(self.args, 'adam_epsilon', 1e-8)
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters, 
            lr=learning_rate, 
            eps=adam_epsilon
        )
        
        logger.info(f"Initialized AdamW optimizer with lr={learning_rate}, eps={adam_epsilon}")

        # Set up learning rate scheduler
        scheduler_type = getattr(self.args, 'scheduler', 'linear_scheduler')
        
        if scheduler_type == 'linear_scheduler':
            warmup_steps = getattr(self.args, 'warmup_steps', int(0.1 * total_training_steps))
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer, 
                num_warmup_steps=warmup_steps, 
                num_training_steps=total_training_steps
            )
            logger.info(f"Initialized linear scheduler with {warmup_steps} warmup steps")
            
        elif scheduler_type == 'plateau_scheduler':
            patience = getattr(self.args, 'scheduler_patience', 5)
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, 
                mode='max', 
                patience=patience, 
                verbose=True,
                factor=getattr(self.args, 'scheduler_factor', 0.5)
            )
            logger.info(f"Initialized plateau scheduler with patience={patience}")
            
        else:
            self.scheduler = None
            logger.info("No scheduler initialized")
    
    def save_checkpoint(self, save_path, epoch=None, is_best=False):
        """
        Save a complete training checkpoint including optimizer and scheduler states.
        
        Args:
            save_path: Directory path to save the checkpoint
            epoch: Current epoch number (optional)
            is_best: Whether this is the best checkpoint so far
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(save_path, safe_serialization=False)
        
        # Save tokenizer if available
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_path)
        
        # Save optimizer state
        if self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), save_path / "optimizer.pt")
        
        # Save scheduler state
        if self.scheduler is not None:
            torch.save(self.scheduler.state_dict(), save_path / "scheduler.pt")
        
        # Save training state
        training_state = {
            'global_step': self.global_step,
            'current_epoch': epoch or self.current_epoch,
            'best_score': self.best_score,
            'args': vars(self.args)
        }
        torch.save(training_state, save_path / "training_state.pt")
        
        logger.info(f"{'Best ' if is_best else ''}Checkpoint saved to {save_path}")
    
    def load_checkpoint(self, load_path):
        """
        Load a complete training checkpoint including optimizer and scheduler states.
        
        Args:
            load_path: Directory path to load the checkpoint from
            
        Returns:
            bool: True if checkpoint was loaded successfully, False otherwise
        """
        load_path = Path(load_path)
        
        if not load_path.exists():
            logger.warning(f"Checkpoint path {load_path} does not exist")
            return False
        
        try:
            # Load model
            model_file = load_path / "pytorch_model.bin"
            if model_file.exists():
                self.model.load_state_dict(
                    torch.load(model_file, map_location=self.device)
                )
                logger.info("Model state loaded from checkpoint")
            
            # Load optimizer state
            optimizer_file = load_path / "optimizer.pt"
            if optimizer_file.exists() and self.optimizer is not None:
                self.optimizer.load_state_dict(
                    torch.load(optimizer_file, map_location=self.device)
                )
                logger.info("Optimizer state loaded from checkpoint")
            
            # Load scheduler state
            scheduler_file = load_path / "scheduler.pt"
            if scheduler_file.exists() and self.scheduler is not None:
                self.scheduler.load_state_dict(
                    torch.load(scheduler_file, map_location=self.device)
                )
                logger.info("Scheduler state loaded from checkpoint")
            
            # Load training state
            training_state_file = load_path / "training_state.pt"
            if training_state_file.exists():
                training_state = torch.load(training_state_file, map_location=self.device)
                self.global_step = training_state.get('global_step', 0)
                self.current_epoch = training_state.get('current_epoch', 0)
                self.best_score = training_state.get('best_score', None)
                logger.info(f"Training state loaded: step={self.global_step}, epoch={self.current_epoch}")
            
            logger.info(f"Successfully loaded checkpoint from {load_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint from {load_path}: {e}")
            return False
    def set_datasets(self, train_dataset=None, dev_dataset=None, 
                    train_processor=None, dev_processor=None):
        """Set training and development datasets with their processors."""
        self.train_dataset = train_dataset
        self.dev_dataset = dev_dataset
        self.train_processor = train_processor
        self.dev_processor = dev_processor
        
    def train_epoch(self, epoch, train_dataloader, gradient_accumulation_steps=4):
        """
        Train the model for one epoch with improved optimization and checkpointing.
        
        Args:
            epoch: Current epoch number
            train_dataloader: DataLoader for training data
            gradient_accumulation_steps: Steps to accumulate gradients before update
            
        Returns:
            Average loss for the epoch
        """
        if self.optimizer is None:
            raise ValueError("Optimizer not initialized. Call setup_optimizer_and_scheduler() first.")
        
        logger.info(f"Training epoch {epoch + 1}")
        
        self.model.train()
        total_loss = 0
        num_batches = 0
        self.current_epoch = epoch
        
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
        
        for step, batch in enumerate(pbar):
            # Move batch to device
            batch = tuple(t.to(self.device) for t in batch)
            
            # Convert batch to model inputs
            inputs = self.train_processor.batch_to_dict(batch)
            
            # Forward pass
            outputs, loss = self.model(**inputs)
            
            # Scale loss for gradient accumulation
            loss = loss / gradient_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update model parameters every gradient_accumulation_steps
            if (step + 1) % gradient_accumulation_steps == 0:
                # Clip gradients to prevent exploding gradients
                if hasattr(self.args, 'max_grad_norm'):
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.args.max_grad_norm
                    )
                
                # Optimizer step
                self.optimizer.step()
                
                # Scheduler step (for linear scheduler)
                if self.scheduler is not None and not isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step()
                
                # Reset gradients
                self.optimizer.zero_grad()
                
                # Update global step
                self.global_step += 1
            
            # Track loss (unscaled for reporting)
            batch_loss = loss.item() * gradient_accumulation_steps
            total_loss += batch_loss
            num_batches += 1
            
            # Update progress bar
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'Loss': f'{batch_loss:.5f}',
                'Avg Loss': f'{total_loss / num_batches:.5f}',
                'LR': f'{current_lr:.2e}',
                'Step': self.global_step
            })
        
        # Handle final batch if gradients weren't updated
        if (step + 1) % gradient_accumulation_steps != 0:
            if hasattr(self.args, 'max_grad_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.args.max_grad_norm
                )
            self.optimizer.step()
            if self.scheduler is not None and not isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step()
            self.optimizer.zero_grad()
            self.global_step += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        logger.info(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.5f}, Global step: {self.global_step}")
        
        return avg_loss
    
    def update_scheduler_on_metric(self, metric_value):
        """
        Update scheduler based on a metric (for ReduceLROnPlateau).
        
        Args:
            metric_value: The metric value to base scheduler updates on
        """
        if self.scheduler is not None and isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(metric_value)
            logger.info(f"Scheduler updated with metric value: {metric_value}")
    
    def train_with_resumption(self, train_dataloader, num_epochs, 
                            gradient_accumulation_steps=4, 
                            save_every_n_epochs=1,
                            checkpoint_path=None):
        """
        Train the model with automatic checkpointing and resumption capability.
        
        Args:
            train_dataloader: DataLoader for training data
            num_epochs: Total number of epochs to train
            gradient_accumulation_steps: Steps to accumulate gradients
            save_every_n_epochs: Save checkpoint every N epochs
            checkpoint_path: Path to save/load checkpoints
            
        Returns:
            List of average losses per epoch
        """
        if self.optimizer is None:
            # Calculate total training steps for scheduler
            total_steps = len(train_dataloader) * num_epochs // gradient_accumulation_steps
            self.setup_optimizer_and_scheduler(total_steps)
        
        # Try to resume from checkpoint if path provided
        start_epoch = 0
        if checkpoint_path:
            checkpoint_path = Path(checkpoint_path)
            if self.load_checkpoint(checkpoint_path):
                start_epoch = self.current_epoch
                logger.info(f"Resuming training from epoch {start_epoch + 1}")
        
        epoch_losses = []
        
        try:
            for epoch in range(start_epoch, num_epochs):
                # Train one epoch
                avg_loss = self.train_epoch(epoch, train_dataloader, gradient_accumulation_steps)
                epoch_losses.append(avg_loss)
                
                # Save checkpoint periodically
                if checkpoint_path and (epoch + 1) % save_every_n_epochs == 0:
                    self.save_checkpoint(checkpoint_path, epoch)
                
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            if checkpoint_path:
                logger.info("Saving checkpoint before exit...")
                self.save_checkpoint(checkpoint_path, epoch)
            raise
        
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            if checkpoint_path:
                logger.info("Saving checkpoint before exit...")
                self.save_checkpoint(checkpoint_path, epoch)
            raise
        
        return epoch_losses
    
    def predict(self, dataset=None, processor=None):
        """
        Run prediction/evaluation on the given dataset.
        
        Args:
            dataset: Dataset to evaluate on (uses dev_dataset if None)
            processor: Processor for the dataset (uses dev_processor if None)
            
        Returns:
            Tuple of (all_labels, predictions, prediction_probabilities, average_loss)
        """
        # Use provided dataset/processor or fall back to instance variables
        eval_dataset = dataset if dataset is not None else self.dev_dataset
        eval_processor = processor if processor is not None else self.dev_processor
        
        if eval_dataset is None:
            eval_dataset = self.train_dataset
            eval_processor = self.train_processor
            
        if eval_dataset is None:
            raise ValueError("No dataset available for prediction")
        
        # Set up evaluation
        self.args.eval_batch_size = getattr(
            self.args, 'per_gpu_eval_batch_size', 64
        )
        
        eval_sampler = SequentialSampler(eval_dataset)
        eval_dataloader = DataLoader(
            eval_dataset, 
            sampler=eval_sampler, 
            batch_size=self.args.eval_batch_size,
            collate_fn=eval_processor.collator
        )
        
        # Log evaluation info
        logger.info(f"Starting evaluation on {len(eval_dataset)} examples")
        logger.info(f"Evaluation batch size: {self.args.eval_batch_size}")
        
        # Initialize tracking variables
        all_labels = []
        predictions = []
        prediction_probs = []
        total_loss = 0.0
        num_batches = 0
        
        # Set model to evaluation mode
        self.model.eval()
        
        start_time = timeit.default_timer()
        
        with torch.no_grad():
            for step, batch in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
                # Move batch to device
                batch = tuple(t.to(self.device) for t in batch)
                
                # Convert batch to model inputs
                inputs = eval_processor.batch_to_dict(batch)
                
                # Collect true labels
                all_labels.extend(inputs['labels'].tolist())
                
                # Forward pass
                outputs, loss = self.model(**inputs)
                
                # Track loss if we have a dev dataset
                if dataset is not None or self.dev_dataset is not None:
                    total_loss += loss.item()
                    num_batches += 1
                
                # Process predictions based on mode
                if 'multiclass' in getattr(self.args, 'mode', ''):
                    # For multiclass, take argmax to get predicted classes
                    batch_predictions = torch.argmax(outputs, dim=2)
                    predictions.extend(batch_predictions.detach().cpu().numpy().tolist())
                    
                    # Store probabilities if needed
                    batch_probs = torch.softmax(outputs, dim=2)
                    prediction_probs.extend(batch_probs.detach().cpu().numpy().tolist())
        
        # Calculate timing
        eval_time = timeit.default_timer() - start_time
        logger.info(
            f"Evaluation completed in {eval_time:.2f}s "
            f"({eval_time / len(eval_dataset):.4f}s per example)"
        )
        
        # Calculate average loss
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return all_labels, predictions, prediction_probs, avg_loss
    
    def save_model(self, save_path, tokenizer=None):
        """
        Save the model and tokenizer to the specified path (legacy method for compatibility).
        For full checkpointing with optimizer/scheduler, use save_checkpoint() instead.
        
        Args:
            save_path: Directory path to save the model
            tokenizer: Tokenizer to save (uses instance tokenizer if None)
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(save_path, safe_serialization=False)
        
        # Save tokenizer
        tokenizer_to_save = tokenizer or self.tokenizer
        if tokenizer_to_save is not None:
            tokenizer_to_save.save_pretrained(save_path)
            
        logger.info(f"Model and tokenizer saved to {save_path}")
    
    def load_model(self, load_path):
        """
        Load a saved model from the specified path.
        
        Args:
            load_path: Directory path to load the model from
        """
        load_path = Path(load_path)
        
        if not load_path.exists():
            raise FileNotFoundError(f"Model path {load_path} does not exist")
        
        # Load model state
        self.model.load_state_dict(
            torch.load(load_path / "pytorch_model.bin", map_location=self.device)
        )
        
        logger.info(f"Model loaded from {load_path}")
    
    def get_model_info(self):
        """Return information about the current model."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'device': str(self.device),
            'model_class': self.model.__class__.__name__
        }