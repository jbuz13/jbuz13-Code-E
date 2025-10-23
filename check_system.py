#!/usr/bin/env python3
"""
System Verification Script
Checks if your system is ready for LLM fine-tuning
"""

import sys
import platform
import subprocess
from pathlib import Path

def print_header(text):
    """Print a formatted header"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")

def print_success(text):
    """Print success message"""
    print(f"✓ {text}")

def print_error(text):
    """Print error message"""
    print(f"✗ {text}")

def print_warning(text):
    """Print warning message"""
    print(f"⚠ {text}")

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    print(f"Python version: {version_str}")

    if version.major == 3 and version.minor >= 8:
        print_success(f"Python {version_str} is compatible")
        return True
    else:
        print_error(f"Python {version_str} is too old. Need Python 3.8+")
        return False

def check_pytorch():
    """Check if PyTorch is installed and CUDA is available"""
    print_header("Checking PyTorch and CUDA")

    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print_success("PyTorch is installed")

        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            device_count = torch.cuda.device_count()
            print(f"CUDA version: {cuda_version}")
            print(f"Number of GPUs: {device_count}")

            for i in range(device_count):
                device_name = torch.cuda.get_device_name(i)
                device_props = torch.cuda.get_device_properties(i)
                memory_gb = device_props.total_memory / (1024**3)
                compute_capability = f"{device_props.major}.{device_props.minor}"

                print(f"\nGPU {i}: {device_name}")
                print(f"  Memory: {memory_gb:.1f} GB")
                print(f"  Compute Capability: {compute_capability}")

                # Check if compute capability might cause issues
                if device_props.major >= 10:
                    print_warning(f"  GPU has very new architecture (sm_{device_props.major}{device_props.minor})")
                    print_warning("  If you encounter issues, this pipeline uses standard libraries")
                    print_warning("  that handle new architectures gracefully")

            print_success("CUDA is available and working")
            return True
        else:
            print_error("CUDA is not available. Training will be VERY slow on CPU")
            print("  Please install CUDA-enabled PyTorch:")
            print("  Visit: https://pytorch.org/get-started/locally/")
            return False

    except ImportError:
        print_error("PyTorch is not installed")
        print("  Run: pip install -r requirements.txt")
        return False
    except Exception as e:
        print_error(f"Error checking PyTorch: {e}")
        return False

def check_transformers():
    """Check if Transformers library is installed"""
    print_header("Checking Transformers Library")

    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
        print_success("Transformers is installed")
        return True
    except ImportError:
        print_error("Transformers is not installed")
        print("  Run: pip install -r requirements.txt")
        return False

def check_peft_and_bitsandbytes():
    """Check if PEFT and bitsandbytes are installed"""
    print_header("Checking PEFT and Quantization Libraries")

    peft_ok = False
    bnb_ok = False

    try:
        import peft
        print(f"PEFT version: {peft.__version__}")
        print_success("PEFT (Parameter-Efficient Fine-Tuning) is installed")
        peft_ok = True
    except ImportError:
        print_error("PEFT is not installed")
        print("  Run: pip install -r requirements.txt")

    try:
        import bitsandbytes
        print(f"bitsandbytes version: {bitsandbytes.__version__}")
        print_success("bitsandbytes (4-bit quantization) is installed")
        bnb_ok = True
    except ImportError:
        print_error("bitsandbytes is not installed")
        print("  Run: pip install -r requirements.txt")

    return peft_ok and bnb_ok

def check_data_libraries():
    """Check if data processing libraries are installed"""
    print_header("Checking Data Processing Libraries")

    all_ok = True
    libraries = {
        'datasets': 'Datasets',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'PyPDF2': 'PyPDF2'
    }

    for module, name in libraries.items():
        try:
            lib = __import__(module)
            version = getattr(lib, '__version__', 'unknown')
            print(f"{name} version: {version}")
            print_success(f"{name} is installed")
        except ImportError:
            print_error(f"{name} is not installed")
            all_ok = False

    if not all_ok:
        print("\n  Run: pip install -r requirements.txt")

    return all_ok

def check_disk_space():
    """Check if there's enough disk space"""
    print_header("Checking Disk Space")

    try:
        import shutil
        total, used, free = shutil.disk_usage("/")

        total_gb = total / (1024**3)
        used_gb = used / (1024**3)
        free_gb = free / (1024**3)

        print(f"Total disk space: {total_gb:.1f} GB")
        print(f"Used: {used_gb:.1f} GB")
        print(f"Free: {free_gb:.1f} GB")

        # Recommend at least 50GB free for models, checkpoints, and data
        if free_gb >= 50:
            print_success(f"Sufficient disk space available ({free_gb:.1f} GB free)")
            return True
        elif free_gb >= 20:
            print_warning(f"Low disk space ({free_gb:.1f} GB free)")
            print("  Recommended: At least 50GB free for models and checkpoints")
            return True
        else:
            print_error(f"Very low disk space ({free_gb:.1f} GB free)")
            print("  You need at least 20GB free, preferably 50GB+")
            return False

    except Exception as e:
        print_warning(f"Could not check disk space: {e}")
        return True

def check_memory():
    """Check system memory"""
    print_header("Checking System Memory")

    try:
        import psutil
        mem = psutil.virtual_memory()
        total_gb = mem.total / (1024**3)
        available_gb = mem.available / (1024**3)

        print(f"Total RAM: {total_gb:.1f} GB")
        print(f"Available RAM: {available_gb:.1f} GB")

        if total_gb >= 32:
            print_success(f"Excellent RAM capacity ({total_gb:.1f} GB)")
        elif total_gb >= 16:
            print_success(f"Good RAM capacity ({total_gb:.1f} GB)")
        else:
            print_warning(f"Limited RAM ({total_gb:.1f} GB)")
            print("  Recommended: 16GB+ for comfortable training")

        return True

    except ImportError:
        print_warning("psutil not installed, cannot check memory")
        print("  Install with: pip install psutil")
        return True
    except Exception as e:
        print_warning(f"Could not check memory: {e}")
        return True

def check_directory_structure():
    """Check if expected directories exist or create them"""
    print_header("Checking Directory Structure")

    directories = [
        'data',
        'models',
        'checkpoints',
        'logs',
        'outputs'
    ]

    for dir_name in directories:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print_success(f"Directory '{dir_name}' exists")
        else:
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"Created directory: {dir_name}")
            except Exception as e:
                print_error(f"Could not create directory '{dir_name}': {e}")
                return False

    return True

def check_huggingface_token():
    """Check if Hugging Face token is configured"""
    print_header("Checking Hugging Face Configuration")

    token_file = Path.home() / '.huggingface' / 'token'

    if token_file.exists():
        print_success("Hugging Face token found")
        print("  You can download gated models (like Llama)")
        return True
    else:
        print_warning("Hugging Face token not found")
        print("  Some models require authentication")
        print("  To set up:")
        print("    1. Create account at https://huggingface.co")
        print("    2. Get token from https://huggingface.co/settings/tokens")
        print("    3. Run: huggingface-cli login")
        return True

def main():
    """Run all system checks"""
    print("\n" + "="*60)
    print("  LLM TRAINING PIPELINE - SYSTEM VERIFICATION")
    print("="*60)
    print(f"\nPlatform: {platform.platform()}")
    print(f"Architecture: {platform.machine()}")

    checks = [
        ("Python Version", check_python_version),
        ("PyTorch & CUDA", check_pytorch),
        ("Transformers", check_transformers),
        ("PEFT & Quantization", check_peft_and_bitsandbytes),
        ("Data Processing", check_data_libraries),
        ("Disk Space", check_disk_space),
        ("System Memory", check_memory),
        ("Directory Structure", check_directory_structure),
        ("Hugging Face Config", check_huggingface_token),
    ]

    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print_error(f"Unexpected error in {name}: {e}")
            results.append((name, False))

    # Print summary
    print_header("SUMMARY")

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {name}: {status}")

    print(f"\nPassed: {passed}/{total} checks")

    if passed == total:
        print_success("\nYour system is ready for LLM training!")
        print("\nNext steps:")
        print("  1. Place your training data in the 'data' directory")
        print("  2. Run: python train.py")
        print("  3. Monitor progress in 'training.log'")
        return 0
    else:
        print_error("\nSome checks failed. Please fix the issues above.")
        print("\nTo install missing packages:")
        print("  pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())
