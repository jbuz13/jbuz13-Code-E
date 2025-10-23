# Quick Start Guide

Get up and running with the LLM Training Pipeline in under 10 minutes!

## 🚀 Fast Track (3 Commands)

### Windows

```powershell
# 1. Setup
.\setup.ps1

# 2. Verify
python check_system.py

# 3. Train (after adding your PDFs to data/)
python train.py
```

### Linux/macOS

```bash
# 1. Setup
python setup.py

# 2. Verify
python check_system.py

# 3. Train (after adding your PDFs to data/)
python train.py
```

## 📝 Detailed Steps

### Step 1: Setup (5 minutes)

**Windows:**
```powershell
.\setup.ps1
```

**Linux/macOS:**
```bash
python setup.py
```

This will:
- ✅ Create virtual environment
- ✅ Install PyTorch with CUDA
- ✅ Install all dependencies
- ✅ Create necessary directories
- ✅ Generate sample config

**What to do while waiting:**
- Grab a coffee ☕
- Gather your training data (PDF files)

### Step 2: Verify System (30 seconds)

```bash
python check_system.py
```

**Expected output:**
```
✓ Python Version: PASS
✓ PyTorch & CUDA: PASS
✓ Transformers: PASS
...
Your system is ready for LLM training!
```

**If something fails:**
- Check the error message
- Most issues are missing packages: `pip install -r requirements.txt`
- CUDA issues? Install from: https://developer.nvidia.com/cuda-downloads

### Step 3: Prepare Data (2 minutes)

1. Create/find your training data (PDFs)
2. Place them in the `data/` directory:

```
data/
├── document1.pdf
├── document2.pdf
└── more_documents/
    └── document3.pdf
```

**Tips:**
- Any number of PDFs works
- Subdirectories are supported
- More data = better results
- Minimum recommended: ~10 PDFs

### Step 4: Train Your Model (2-4 hours)

```bash
python train.py
```

**What happens:**
1. Loads Phi-3-mini model (1.3B parameters)
2. Processes your PDFs
3. Trains with 4-bit quantization (saves VRAM)
4. Saves checkpoints every 100 steps
5. Saves final model to `models/final_model/`

**Monitor progress:**
```bash
# Watch logs in real-time
tail -f logs/training_*.log  # Linux/macOS
Get-Content logs\training_*.log -Wait  # Windows

# Or use TensorBoard
tensorboard --logdir=logs
```

**Training will show:**
```
Epoch 1/3
[=====>........................] 25% | Loss: 2.45 | ETA: 2h 15m
```

### Step 5: Test Your Model (Immediate)

```bash
python inference.py --mode interactive
```

**Try asking:**
```
You: What are the main topics in the training data?
Assistant: Based on the documents, the main topics include...

You: Explain the procedures for...
Assistant: The procedures involve...
```

**Commands:**
- `quit` - Exit
- `clear` - Clear history
- `params` - Adjust generation settings

## 🎯 Quick Tips

### Start Small
If you're testing, use fewer PDFs and fewer epochs:
```bash
python train.py --epochs 1
```

### Increase Quality
For better results (takes longer):
```bash
python train.py --epochs 5 --batch-size 8
```

### Use a Different Model
```bash
# Smaller/faster
python train.py --model "meta-llama/Llama-3.2-1B-Instruct"

# Better quality
python train.py --model "meta-llama/Llama-3.2-3B-Instruct"
```

### Out of Memory?
Reduce batch size:
```bash
python train.py --batch-size 2
```

## ⚡ One-Liner Reference

```bash
# Complete workflow
python setup.py && python check_system.py && python train.py && python inference.py --mode test
```

## 🐛 Common Issues

### "CUDA not available"
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### "No PDF files found"
- Make sure PDFs are in `data/` directory
- Check subdirectories are supported
- Verify PDF files aren't corrupted

### "Out of memory"
```bash
# Use smaller batch size
python train.py --batch-size 1

# Or use a smaller model
python train.py --model "microsoft/Phi-3-mini-4k-instruct"
```

### "Module not found"
```bash
# Reinstall dependencies
pip install -r requirements.txt
```

## 📊 Expected Timeline

| Task | Time |
|------|------|
| Setup | 5 minutes |
| Verify | 30 seconds |
| Prepare Data | 2-5 minutes |
| Training (1000 examples, Phi-3) | 2-4 hours |
| Testing | Immediate |
| **Total (first time)** | **~3-5 hours** |

## 🎓 Next Steps

After your first successful training:

1. **Experiment with Parameters**
   - Try different learning rates
   - Increase epochs for better quality
   - Adjust batch size for your GPU

2. **Try Different Models**
   - Llama-3.2-3B for better quality
   - Mistral-7B for best results (if you have VRAM)

3. **Customize the Pipeline**
   - Edit prompt templates in `train.py`
   - Add support for other data formats
   - Adjust LoRA configuration

4. **Production Deployment**
   - Save and version your models
   - Create API endpoints for inference
   - Monitor model performance

## 📚 Learn More

- [Full README](README.md) - Comprehensive documentation
- [Troubleshooting](README.md#troubleshooting) - Common issues and solutions
- [Advanced Usage](README.md#advanced-usage) - Customize the pipeline

## ✅ Checklist

Before you start:
- [ ] Python 3.8+ installed
- [ ] NVIDIA GPU with CUDA (recommended)
- [ ] 50GB+ free disk space
- [ ] Training data (PDFs) ready

Setup:
- [ ] Run setup script
- [ ] Verify system check passes
- [ ] PDFs added to data/ directory

Training:
- [ ] Start training
- [ ] Monitor progress
- [ ] Wait for completion

Testing:
- [ ] Run inference
- [ ] Test with sample questions
- [ ] Verify output quality

## 🎉 Success!

If you've made it here, congratulations! You have:
- ✅ Set up a production-ready LLM training pipeline
- ✅ Trained a model on your custom data
- ✅ Tested your model with real queries

**What's next?**
- Share your results!
- Experiment with different configurations
- Deploy your model to production

---

**Need help?** Check the [full README](README.md) or run `python check_system.py` to diagnose issues.

**Want more?** See [Advanced Usage](README.md#advanced-usage) for customization options.

Happy training! 🚀
