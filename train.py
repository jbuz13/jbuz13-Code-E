#!/usr/bin/env python3
"""
Production-Ready LLM Fine-Tuning Pipeline
Optimized for RTX 5090 and modern GPUs
Uses standard libraries (no Unsloth dependency issues)
"""

import os
import sys
import json
import logging
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from datasets import Dataset as HFDataset

import pandas as pd
import numpy as np
from tqdm import tqdm

# PDF Processing
try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: PDF libraries not available. Install with: pip install PyPDF2 pdfplumber")


@dataclass
class Config:
    """Configuration for training pipeline"""

    # Model Configuration
    MODEL_NAME: str = "microsoft/Phi-3-mini-4k-instruct"  # 1.3B params, fits easily
    # Alternatives:
    # "meta-llama/Llama-3.2-1B-Instruct"  # Faster, smaller
    # "meta-llama/Llama-3.2-3B-Instruct"  # Better quality
    # "mistralai/Mistral-7B-Instruct-v0.3"  # Best quality

    # Training Configuration
    NUM_EPOCHS: int = 3
    BATCH_SIZE: int = 4  # Increase to 8-16 for RTX 5090
    GRADIENT_ACCUMULATION_STEPS: int = 4  # Effective batch = BATCH_SIZE * this
    LEARNING_RATE: float = 2e-4
    MAX_SEQ_LENGTH: int = 2048  # Can increase to 4096 on RTX 5090
    WARMUP_STEPS: int = 100
    LOGGING_STEPS: int = 10
    SAVE_STEPS: int = 100
    EVAL_STEPS: int = 100

    # LoRA Configuration
    LORA_R: int = 16  # Rank - increase to 32 or 64 for better quality
    LORA_ALPHA: int = 32  # Alpha - typically 2x rank
    LORA_DROPOUT: float = 0.05
    LORA_TARGET_MODULES: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])

    # Quantization Configuration
    USE_4BIT: bool = True
    BNB_4BIT_COMPUTE_DTYPE: str = "float16"
    BNB_4BIT_QUANT_TYPE: str = "nf4"
    USE_NESTED_QUANT: bool = True

    # Data Configuration
    DATA_DIR: str = "data"
    OUTPUT_DIR: str = "models"
    CHECKPOINT_DIR: str = "checkpoints"
    LOG_DIR: str = "logs"

    # System Configuration
    NUM_WORKERS: int = 4  # Increase to 8-16 on high-end systems
    SEED: int = 42

    # Evaluation
    EVAL_RATIO: float = 0.1  # 10% of data for validation


def setup_logging(config: Config) -> logging.Logger:
    """Setup logging to file and console"""
    log_dir = Path(config.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"training_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging to: {log_file}")

    return logger


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def load_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file"""
    if not PDF_AVAILABLE:
        raise ImportError("PDF libraries not installed")

    text = ""

    try:
        # Try pdfplumber first (better for complex PDFs)
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        # Fallback to PyPDF2
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e2:
            raise Exception(f"Failed to read PDF with both methods: {e}, {e2}")

    return text


def process_pdf_directory(data_dir: Path, logger: logging.Logger) -> List[Dict[str, str]]:
    """Process all PDFs in a directory and create training examples"""
    logger.info(f"Processing PDFs from: {data_dir}")

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = list(data_dir.glob("**/*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files")

    if len(pdf_files) == 0:
        raise ValueError(f"No PDF files found in {data_dir}")

    examples = []

    for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
        try:
            text = load_pdf(pdf_path)

            # Split into chunks for training
            # Each chunk becomes a training example
            chunks = split_text_into_chunks(text, max_length=1000, overlap=100)

            for i, chunk in enumerate(chunks):
                example = {
                    "text": chunk,
                    "source": pdf_path.name,
                    "chunk_id": i,
                }
                examples.append(example)

        except Exception as e:
            logger.error(f"Error processing {pdf_path}: {e}")
            continue

    logger.info(f"Created {len(examples)} training examples from {len(pdf_files)} PDFs")
    return examples


def split_text_into_chunks(text: str, max_length: int = 1000, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + max_length
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap  # Overlap for context

    return chunks


def create_instruction_prompt(text: str) -> str:
    """Create an instruction-following prompt from text"""
    # You can customize this based on your use case
    prompt = f"""<|system|>
You are a helpful AI assistant specialized in technical documentation and procedures. Provide accurate, detailed information based on the training data.
<|user|>
Based on the following information, answer questions and provide guidance:

{text}
<|assistant|>
"""
    return prompt


class InstructionDataset(Dataset):
    """Custom dataset for instruction fine-tuning"""

    def __init__(self, examples: List[Dict[str, str]], tokenizer, max_length: int):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        text = create_instruction_prompt(example["text"])

        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(),
            "attention_mask": encoded["attention_mask"].squeeze(),
            "labels": encoded["input_ids"].squeeze(),  # For causal LM
        }


def load_model_and_tokenizer(config: Config, logger: logging.Logger):
    """Load model and tokenizer with quantization"""
    logger.info(f"Loading model: {config.MODEL_NAME}")

    # Setup quantization
    if config.USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE),
            bnb_4bit_use_double_quant=config.USE_NESTED_QUANT,
        )
        logger.info("Using 4-bit quantization (QLoRA)")
    else:
        bnb_config = None
        logger.info("Using full precision (no quantization)")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        padding_side="right",  # Important for training
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token")

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    # Prepare model for k-bit training
    if config.USE_4BIT:
        model = prepare_model_for_kbit_training(model)
        logger.info("Prepared model for k-bit training")

    # Setup LoRA
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        target_modules=config.LORA_TARGET_MODULES,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    logger.info("Applied LoRA adapters")

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    logger.info(f"Total params: {total_params:,}")

    return model, tokenizer


def prepare_datasets(config: Config, logger: logging.Logger):
    """Prepare training and validation datasets"""
    data_dir = Path(config.DATA_DIR)

    # Load and process PDFs
    examples = process_pdf_directory(data_dir, logger)

    # Shuffle examples
    np.random.shuffle(examples)

    # Split into train/val
    split_idx = int(len(examples) * (1 - config.EVAL_RATIO))
    train_examples = examples[:split_idx]
    val_examples = examples[split_idx:]

    logger.info(f"Training examples: {len(train_examples)}")
    logger.info(f"Validation examples: {len(val_examples)}")

    return train_examples, val_examples


def train(config: Config, logger: logging.Logger):
    """Main training function"""
    logger.info("="*60)
    logger.info("Starting LLM Fine-Tuning Pipeline")
    logger.info("="*60)

    # Set seed
    set_seed(config.SEED)
    logger.info(f"Random seed set to: {config.SEED}")

    # Check CUDA
    if not torch.cuda.is_available():
        logger.error("CUDA not available! Training will be extremely slow.")
        logger.error("Please install CUDA-enabled PyTorch")
        return

    device_name = torch.cuda.get_device_name(0)
    device_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    logger.info(f"Using GPU: {device_name} ({device_memory:.1f} GB)")

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config, logger)

    # Prepare datasets
    train_examples, val_examples = prepare_datasets(config, logger)

    train_dataset = InstructionDataset(train_examples, tokenizer, config.MAX_SEQ_LENGTH)
    val_dataset = InstructionDataset(val_examples, tokenizer, config.MAX_SEQ_LENGTH)

    # Create output directories
    output_dir = Path(config.OUTPUT_DIR)
    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        warmup_steps=config.WARMUP_STEPS,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        eval_steps=config.EVAL_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        dataloader_num_workers=config.NUM_WORKERS,
        remove_unused_columns=False,
        report_to="tensorboard",
        logging_dir=config.LOG_DIR,
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Start training
    logger.info("Starting training...")
    logger.info(f"Total training steps: {len(train_dataset) // (config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS) * config.NUM_EPOCHS}")

    try:
        train_result = trainer.train()

        # Save final model
        final_model_path = output_dir / "final_model"
        trainer.save_model(str(final_model_path))
        tokenizer.save_pretrained(str(final_model_path))

        logger.info(f"Model saved to: {final_model_path}")

        # Save training metrics
        metrics = train_result.metrics
        metrics_file = output_dir / "training_metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)

        logger.info("Training completed successfully!")
        logger.info(f"Final training loss: {metrics.get('train_loss', 'N/A')}")

    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Fine-tune LLM on custom data")
    parser.add_argument("--config", type=str, help="Path to config JSON file")
    parser.add_argument("--model", type=str, help="Model name/path")
    parser.add_argument("--data-dir", type=str, help="Data directory")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")

    args = parser.parse_args()

    # Initialize config
    config = Config()

    # Override with config file if provided
    if args.config:
        with open(args.config) as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)

    # Override with command line args
    if args.model:
        config.MODEL_NAME = args.model
    if args.data_dir:
        config.DATA_DIR = args.data_dir
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size

    # Setup logging
    logger = setup_logging(config)

    # Print configuration
    logger.info("Configuration:")
    for key, value in config.__dict__.items():
        logger.info(f"  {key}: {value}")

    # Run training
    train(config, logger)


if __name__ == "__main__":
    main()
