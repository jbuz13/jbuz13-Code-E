#!/usr/bin/env python3
"""
Inference Script for Fine-Tuned LLM
Test and interact with your trained model
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional, List

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


class ModelInference:
    """Handle model loading and inference"""

    def __init__(self, model_path: str, use_4bit: bool = True):
        """
        Initialize the model for inference

        Args:
            model_path: Path to the trained model
            use_4bit: Whether to use 4-bit quantization
        """
        self.model_path = Path(model_path)
        self.use_4bit = use_4bit

        print(f"Loading model from: {self.model_path}")

        # Check if path exists
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at: {self.model_path}")

        # Setup quantization if requested
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            print("Using 4-bit quantization")
        else:
            bnb_config = None
            print("Using full precision")

        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
        )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        print("Loading model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        self.model.eval()
        print("Model loaded successfully!")

        # Print device info
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            print(f"Using GPU: {device_name}")
        else:
            print("Warning: Running on CPU (will be slow)")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
    ) -> str:
        """
        Generate text from a prompt

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling (vs greedy decoding)

        Returns:
            Generated text
        """
        # Format prompt
        formatted_prompt = self.format_prompt(prompt)

        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        # Move to GPU if available
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the new generation (remove prompt)
        # This is a simple approach - may need adjustment based on model
        if formatted_prompt in generated_text:
            generated_text = generated_text[len(formatted_prompt):].strip()

        return generated_text

    def format_prompt(self, user_input: str) -> str:
        """Format user input into a proper prompt"""
        # Adjust this based on your training prompt format
        prompt = f"""<|system|>
You are a helpful AI assistant specialized in technical documentation and procedures. Provide accurate, detailed information based on your training.
<|user|>
{user_input}
<|assistant|>
"""
        return prompt

    def chat(self, history: Optional[List[dict]] = None) -> str:
        """
        Multi-turn chat interface

        Args:
            history: List of previous messages [{"role": "user", "content": "..."}, ...]

        Returns:
            Model response
        """
        if history is None:
            history = []

        # Build conversation context
        conversation = "<|system|>\nYou are a helpful AI assistant specialized in technical documentation and procedures.\n"

        for msg in history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                conversation += f"<|user|>\n{content}\n"
            elif role == "assistant":
                conversation += f"<|assistant|>\n{content}\n"

        conversation += "<|assistant|>\n"

        # Generate response
        inputs = self.tokenizer(
            conversation,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just the new response
        if conversation in response:
            response = response[len(conversation):].strip()

        return response


def interactive_mode(model_path: str):
    """Interactive chat mode"""
    print("\n" + "="*60)
    print("  INTERACTIVE MODE")
    print("="*60)
    print("\nLoading model...")

    inference = ModelInference(model_path)

    print("\n" + "="*60)
    print("  Model ready! Type your questions below.")
    print("  Commands:")
    print("    'quit' or 'exit' - Exit the program")
    print("    'clear' - Clear conversation history")
    print("    'params' - Adjust generation parameters")
    print("="*60 + "\n")

    history = []

    # Default generation parameters
    gen_params = {
        "max_new_tokens": 256,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
    }

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['quit', 'exit']:
                print("\nGoodbye!")
                break

            if user_input.lower() == 'clear':
                history = []
                print("\nConversation history cleared.")
                continue

            if user_input.lower() == 'params':
                print("\nCurrent parameters:")
                for key, value in gen_params.items():
                    print(f"  {key}: {value}")
                print("\nTo change, type: param_name=value (e.g., temperature=0.5)")
                continue

            # Check if setting a parameter
            if '=' in user_input and user_input.split('=')[0].strip() in gen_params:
                param, value = user_input.split('=')
                param = param.strip()
                try:
                    value = float(value.strip()) if '.' in value else int(value.strip())
                    gen_params[param] = value
                    print(f"\nSet {param} = {value}")
                except ValueError:
                    print("\nInvalid value. Use numeric values.")
                continue

            # Generate response
            print("\nAssistant: ", end="", flush=True)
            response = inference.generate(user_input, **gen_params)
            print(response)

            # Update history
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            print("\n\nInterrupted. Type 'quit' to exit.")
        except Exception as e:
            print(f"\nError: {e}")


def test_mode(model_path: str):
    """Run predefined test examples"""
    print("\n" + "="*60)
    print("  TEST MODE")
    print("="*60)
    print("\nLoading model...")

    inference = ModelInference(model_path)

    print("\n" + "="*60)
    print("  Running test examples...")
    print("="*60)

    # Define test examples
    test_examples = [
        "What are the main safety procedures?",
        "Explain the maintenance process.",
        "What equipment specifications are important?",
        "How do I troubleshoot common issues?",
    ]

    for i, example in enumerate(test_examples, 1):
        print(f"\n{'='*60}")
        print(f"Test {i}/{len(test_examples)}")
        print(f"{'='*60}")
        print(f"\nQuestion: {example}")
        print("\nAnswer: ", end="", flush=True)

        response = inference.generate(
            example,
            max_new_tokens=256,
            temperature=0.7,
        )
        print(response)

    print(f"\n{'='*60}")
    print("  Tests completed!")
    print(f"{'='*60}\n")


def query_mode(model_path: str, question: str):
    """Answer a single question"""
    print("\nLoading model...")
    inference = ModelInference(model_path)

    print(f"\nQuestion: {question}")
    print("\nAnswer: ", end="", flush=True)

    response = inference.generate(question)
    print(response)
    print()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Inference with fine-tuned LLM")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/final_model",
        help="Path to trained model (default: models/final_model)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "test", "query"],
        default="interactive",
        help="Inference mode (default: interactive)"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question for query mode"
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization"
    )

    args = parser.parse_args()

    # Validate model path
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"\nError: Model not found at {model_path}")
        print("\nAvailable models:")
        models_dir = Path("models")
        if models_dir.exists():
            for subdir in models_dir.iterdir():
                if subdir.is_dir():
                    print(f"  - {subdir}")
        else:
            print("  No models directory found")
        print("\nHave you run training yet? (python train.py)")
        sys.exit(1)

    # Run appropriate mode
    if args.mode == "interactive":
        interactive_mode(str(model_path))
    elif args.mode == "test":
        test_mode(str(model_path))
    elif args.mode == "query":
        if not args.question:
            print("\nError: --question required for query mode")
            sys.exit(1)
        query_mode(str(model_path), args.question)


if __name__ == "__main__":
    main()
