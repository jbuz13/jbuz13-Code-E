# Local LLM Training Pipeline

<div align="center">

**Production-Ready Fine-Tuning Pipeline for Local Language Models**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

## 🎯 Overview

A production-ready, battle-tested fine-tuning pipeline for training large language models on custom data. Optimized for modern GPUs (RTX 4090, RTX 5090, etc.) and designed to be stable, efficient, and easy to use.

### Key Features

- ✅ **Modern GPU Support** - Handles latest NVIDIA architectures gracefully
- ✅ **Zero Dependency Hell** - Uses stable, standard libraries (no Unsloth issues!)
- ✅ **Memory Optimized** - 4-bit QLoRA for fitting large models in limited VRAM
- ✅ **Fully Automated** - One-command setup and training
- ✅ **Production Quality** - Error handling, logging, checkpointing, monitoring
- ✅ **Easy Customization** - Simple configuration for different models and datasets

## 🚀 Quick Start

### One-Command Setup

**Windows (PowerShell):**
```powershell
.\setup.ps1
```

**Linux/macOS:**
```bash
python setup.py
```

### Verify Installation

```bash
python check_system.py
```

### Start Training

```bash
# Add your PDF files to the data/ directory
python train.py
```

### Test Your Model

```bash
python inference.py --mode interactive
```

## 📋 Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [Hardware Requirements](#hardware-requirements)
- [Troubleshooting](#troubleshooting)
- [Advanced Usage](#advanced-usage)
- [Contributing](#contributing)

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- NVIDIA GPU with CUDA support (recommended)
- 16GB+ RAM (32GB+ recommended)
- 50GB+ free disk space

### Automated Setup

#### Windows

```powershell
# Clone or download this repository
cd llm-training-pipeline

# Run automated setup
.\setup.ps1

# Activate virtual environment
.\gse-venv\Scripts\Activate.ps1

# Verify installation
python check_system.py
```

#### Linux/macOS

```bash
# Clone or download this repository
cd llm-training-pipeline

# Run automated setup
python setup.py

# Activate virtual environment (if created)
source gse-venv/bin/activate

# Verify installation
python check_system.py
```

### Manual Installation

If you prefer manual setup:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt

# Verify installation
python check_system.py
```

## 📖 Usage

### Basic Workflow

1. **Prepare Data**: Place your training data (PDF files) in the `data/` directory
2. **Configure**: (Optional) Edit `config_example.json` to customize training
3. **Train**: Run `python train.py`
4. **Test**: Run `python inference.py --mode interactive`

### Directory Structure

```
llm-training-pipeline/
├── data/                   # Your training data (PDFs)
│   └── README.md          # Instructions for data preparation
├── models/                # Trained models
│   └── final_model/       # Your trained model
├── checkpoints/           # Training checkpoints
├── logs/                  # Training logs
├── outputs/               # Other outputs
├── train.py               # Main training script
├── inference.py           # Inference and testing
├── check_system.py        # System verification
├── setup.py               # Setup script (cross-platform)
├── setup.ps1              # Setup script (Windows)
├── requirements.txt       # Python dependencies
├── config_example.json    # Example configuration
└── README.md              # This file
```

## ⚙️ Configuration

### Basic Configuration

Edit `config_example.json` or create your own:

```json
{
  "MODEL_NAME": "microsoft/Phi-3-mini-4k-instruct",
  "NUM_EPOCHS": 3,
  "BATCH_SIZE": 4,
  "LEARNING_RATE": 0.0002,
  "MAX_SEQ_LENGTH": 2048,
  "LORA_R": 16,
  "LORA_ALPHA": 32
}
```

### Command-Line Configuration

Override settings from command line:

```bash
python train.py --model "meta-llama/Llama-3.2-3B-Instruct" --epochs 5 --batch-size 8
```

### Model Selection

Choose from various pre-trained models:

```python
# Smaller, faster (1-2B parameters)
"microsoft/Phi-3-mini-4k-instruct"
"meta-llama/Llama-3.2-1B-Instruct"

# Medium quality (3B parameters)
"meta-llama/Llama-3.2-3B-Instruct"

# Best quality (7B parameters)
"mistralai/Mistral-7B-Instruct-v0.3"
```

## 🎓 Training

### Basic Training

```bash
# Train with default settings
python train.py

# Train with custom config
python train.py --config my_config.json

# Train with command-line overrides
python train.py --epochs 5 --batch-size 8
```

### Monitoring Training

**View logs in real-time:**
```bash
# Linux/macOS
tail -f logs/training_*.log

# Windows PowerShell
Get-Content logs\training_*.log -Wait
```

**TensorBoard:**
```bash
tensorboard --logdir=logs
# Open browser to http://localhost:6006
```

### Training Tips

1. **Start Small**: Use Phi-3-mini for initial testing
2. **Monitor Memory**: Watch GPU memory usage with `nvidia-smi`
3. **Save Checkpoints**: Training saves checkpoints every 100 steps by default
4. **Validate**: Monitor validation loss to avoid overfitting

### Training Time Estimates

On RTX 4090/5090:
- **Phi-3-mini (1.3B)**: 2-4 hours for 1000 examples
- **Llama-3.2-3B**: 4-6 hours for 1000 examples
- **Mistral-7B**: 8-12 hours for 1000 examples

## 🔮 Inference

### Interactive Mode

Chat with your trained model:

```bash
python inference.py --mode interactive
```

Commands in interactive mode:
- Type your question and press Enter
- `quit` or `exit` - Exit the program
- `clear` - Clear conversation history
- `params` - View/adjust generation parameters

### Test Mode

Run predefined test examples:

```bash
python inference.py --mode test
```

### Query Mode

Answer a single question:

```bash
python inference.py --mode query --question "What are the safety procedures?"
```

### Advanced Inference

```bash
# Use different model
python inference.py --model-path models/my_custom_model

# Disable 4-bit quantization (uses more memory)
python inference.py --no-4bit
```

## 💻 Hardware Requirements

### Minimum Requirements

- **GPU**: NVIDIA GPU with 8GB+ VRAM (GTX 1080, RTX 2060, etc.)
- **RAM**: 16GB system RAM
- **Storage**: 50GB free space
- **OS**: Windows 10/11, Linux, or macOS

### Recommended Requirements

- **GPU**: RTX 3090, RTX 4090, RTX 5090 (24GB+ VRAM)
- **RAM**: 32GB+ system RAM
- **Storage**: 100GB+ free space (SSD recommended)
- **OS**: Windows 11 or Ubuntu 22.04+

### Performance Optimization

For high-end systems (RTX 5090 with 32GB VRAM):

```python
# In train.py or config file:
BATCH_SIZE = 8                    # Use that VRAM!
GRADIENT_ACCUMULATION_STEPS = 4   # Effective batch = 32
MAX_SEQ_LENGTH = 4096             # Longer contexts
NUM_WORKERS = 16                  # Use those CPU cores!
```

## 🐛 Troubleshooting

### Common Issues

#### CUDA Not Available

**Symptom**: "CUDA is not available" warning

**Solution**:
1. Install CUDA-enabled PyTorch:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
2. Verify NVIDIA drivers are installed
3. Check GPU with `nvidia-smi`

#### Out of Memory

**Symptom**: "CUDA out of memory" error

**Solutions**:
1. Reduce batch size: `BATCH_SIZE = 2` or `1`
2. Reduce sequence length: `MAX_SEQ_LENGTH = 1024`
3. Use smaller model: `Phi-3-mini` instead of `Mistral-7B`
4. Enable gradient checkpointing (already enabled by default)

#### Slow Training

**Symptom**: Training is very slow

**Solutions**:
1. Verify CUDA is available: `python check_system.py`
2. Increase batch size if you have VRAM: `BATCH_SIZE = 8`
3. Increase num_workers: `NUM_WORKERS = 8`
4. Use faster model for testing: `Phi-3-mini`

#### Import Errors

**Symptom**: "ModuleNotFoundError" or import errors

**Solution**:
```bash
pip install -r requirements.txt
```

### Getting Help

1. Check logs: `logs/training_*.log`
2. Run system check: `python check_system.py`
3. Review error messages carefully
4. Check GitHub Issues

## 🚀 Advanced Usage

### Custom Data Processing

Modify `train.py` to process different data formats:

```python
# Add support for JSON, CSV, TXT, etc.
def process_custom_data(data_dir: Path) -> List[Dict[str, str]]:
    # Your custom logic here
    pass
```

### Custom Prompt Templates

Edit the prompt format in `train.py`:

```python
def create_instruction_prompt(text: str) -> str:
    prompt = f"""<|system|>
Your custom system prompt here
<|user|>
{text}
<|assistant|>
"""
    return prompt
```

### Multi-GPU Training

For multiple GPUs, modify training arguments:

```python
# In train.py TrainingArguments
training_args = TrainingArguments(
    ...
    # Add these for multi-GPU
    ddp_find_unused_parameters=False,
    gradient_checkpointing=True,
)
```

### Hyperparameter Tuning

Experiment with different LoRA settings:

```python
# Higher rank = more parameters = better quality (but slower)
LORA_R = 32  # or 64, 128
LORA_ALPHA = 64  # typically 2x rank

# More layers to fine-tune
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

## 📊 Project Structure

```
llm-training-pipeline/
│
├── Core Scripts
│   ├── train.py              # Main training pipeline
│   ├── inference.py          # Inference and testing
│   └── check_system.py       # System verification
│
├── Setup Scripts
│   ├── setup.py              # Cross-platform setup
│   ├── setup.ps1             # Windows PowerShell setup
│   └── requirements.txt      # Python dependencies
│
├── Data Directories
│   ├── data/                 # Training data (PDFs, etc.)
│   ├── models/               # Trained models
│   ├── checkpoints/          # Training checkpoints
│   ├── logs/                 # Training logs
│   └── outputs/              # Other outputs
│
└── Documentation
    ├── README.md             # This file
    ├── QUICKSTART.md         # Quick start guide
    └── config_example.json   # Example configuration
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for Transformers library
- [Microsoft](https://www.microsoft.com/) for Phi-3 models
- [Meta](https://www.meta.com/) for Llama models
- [Mistral AI](https://mistral.ai/) for Mistral models

## 📚 Additional Resources

- [Hugging Face Documentation](https://huggingface.co/docs)
- [PyTorch Documentation](https://pytorch.org/docs)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)

## 🔄 Changelog

### Version 1.0.0 (2024)
- Initial release
- Support for Phi-3, Llama, and Mistral models
- 4-bit QLoRA training
- PDF data processing
- Interactive inference mode
- Automated setup scripts

---

<div align="center">

**Built with ❤️ for the LLM community**

[Report Bug](https://github.com/yourusername/llm-training-pipeline/issues) · [Request Feature](https://github.com/yourusername/llm-training-pipeline/issues)

</div>
