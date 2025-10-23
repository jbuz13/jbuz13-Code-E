#!/usr/bin/env python3
"""
Setup Script for LLM Training Pipeline
Alternative to PowerShell setup - works on all platforms
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_header(text):
    """Print a formatted header"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step_num, total_steps, text):
    """Print step information"""
    print(f"\n[{step_num}/{total_steps}] {text}")
    print("-" * 60)


def run_command(command, description, check=True):
    """Run a shell command and handle errors"""
    print(f"\n  Running: {description}")
    print(f"  Command: {command}")

    try:
        result = subprocess.run(
            command,
            shell=True,
            check=check,
            capture_output=True,
            text=True
        )

        if result.stdout:
            print(result.stdout)

        if result.returncode == 0:
            print("  ✓ Success")
            return True
        else:
            if result.stderr:
                print(f"  ✗ Error: {result.stderr}")
            return False

    except subprocess.CalledProcessError as e:
        print(f"  ✗ Command failed: {e}")
        if e.stderr:
            print(f"  Error output: {e.stderr}")
        return False
    except Exception as e:
        print(f"  ✗ Unexpected error: {e}")
        return False


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro} is too old")
        print(f"  Please install Python 3.8 or newer")
        return False


def create_directories():
    """Create necessary directories"""
    directories = [
        'data',
        'models',
        'checkpoints',
        'logs',
        'outputs',
    ]

    print("\n  Creating directories...")
    for dir_name in directories:
        dir_path = Path(dir_name)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"    ✓ {dir_name}/")

    return True


def install_pytorch():
    """Install PyTorch with CUDA support"""
    print("\n  Detecting platform...")
    system = platform.system()
    print(f"    Platform: {system}")

    if system == "Windows":
        # Windows with CUDA
        command = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    elif system == "Linux":
        # Linux with CUDA
        command = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    elif system == "Darwin":
        # macOS (no CUDA, use MPS or CPU)
        command = "pip install torch torchvision torchaudio"
    else:
        print(f"    ⚠ Unknown platform: {system}")
        command = "pip install torch torchvision torchaudio"

    print(f"\n  Installing PyTorch (this may take a few minutes)...")
    return run_command(command, "Install PyTorch with CUDA support")


def install_requirements():
    """Install requirements from requirements.txt"""
    print("\n  Installing other dependencies...")

    # Create a temporary requirements file without PyTorch
    # (since we already installed it with CUDA)
    with open('requirements.txt', 'r') as f:
        lines = f.readlines()

    temp_requirements = []
    for line in lines:
        # Skip PyTorch packages (already installed)
        if not any(pkg in line.lower() for pkg in ['torch', 'torchvision', 'torchaudio']):
            temp_requirements.append(line)

    temp_file = Path('temp_requirements.txt')
    with open(temp_file, 'w') as f:
        f.writelines(temp_requirements)

    success = run_command(
        f"pip install -r {temp_file}",
        "Install remaining dependencies"
    )

    # Clean up temp file
    temp_file.unlink()

    return success


def verify_installation():
    """Verify that key packages are installed"""
    print("\n  Verifying installation...")

    packages = [
        'torch',
        'transformers',
        'peft',
        'bitsandbytes',
        'datasets',
    ]

    all_ok = True
    for package in packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            print(f"    ✓ {package} ({version})")
        except ImportError:
            print(f"    ✗ {package} - NOT INSTALLED")
            all_ok = False

    return all_ok


def check_cuda():
    """Check if CUDA is available"""
    print("\n  Checking CUDA availability...")

    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)

            print(f"    ✓ CUDA is available")
            print(f"    CUDA version: {cuda_version}")
            print(f"    GPU count: {device_count}")
            print(f"    GPU 0: {device_name}")
            return True
        else:
            print(f"    ⚠ CUDA is not available")
            print(f"    Training will run on CPU (very slow)")
            print(f"    Install CUDA from: https://developer.nvidia.com/cuda-downloads")
            return False
    except ImportError:
        print(f"    ✗ Could not import torch")
        return False


def create_sample_config():
    """Create a sample training configuration file"""
    print("\n  Creating sample configuration...")

    config = {
        "MODEL_NAME": "microsoft/Phi-3-mini-4k-instruct",
        "NUM_EPOCHS": 3,
        "BATCH_SIZE": 4,
        "LEARNING_RATE": 2e-4,
        "MAX_SEQ_LENGTH": 2048,
        "LORA_R": 16,
        "LORA_ALPHA": 32,
    }

    config_file = Path('config_example.json')
    import json
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"    ✓ Created {config_file}")
    print(f"    Edit this file to customize training parameters")

    return True


def main():
    """Main setup process"""
    print_header("LLM TRAINING PIPELINE - SETUP")

    print(f"Platform: {platform.platform()}")
    print(f"Python: {sys.version}")

    total_steps = 8
    current_step = 0

    # Step 1: Check Python version
    current_step += 1
    print_step(current_step, total_steps, "Checking Python Version")
    if not check_python_version():
        print("\n✗ Setup failed: Python version incompatible")
        return 1

    # Step 2: Create directories
    current_step += 1
    print_step(current_step, total_steps, "Creating Directory Structure")
    if not create_directories():
        print("\n✗ Setup failed: Could not create directories")
        return 1

    # Step 3: Upgrade pip
    current_step += 1
    print_step(current_step, total_steps, "Upgrading pip")
    run_command(
        f"{sys.executable} -m pip install --upgrade pip",
        "Upgrade pip to latest version"
    )

    # Step 4: Install PyTorch
    current_step += 1
    print_step(current_step, total_steps, "Installing PyTorch with CUDA")
    if not install_pytorch():
        print("\n⚠ PyTorch installation had issues")
        print("  Continuing anyway...")

    # Step 5: Install other requirements
    current_step += 1
    print_step(current_step, total_steps, "Installing Other Dependencies")
    if not install_requirements():
        print("\n⚠ Some dependencies may not have installed correctly")
        print("  Continuing anyway...")

    # Step 6: Verify installation
    current_step += 1
    print_step(current_step, total_steps, "Verifying Installation")
    if not verify_installation():
        print("\n⚠ Some packages are missing")
        print("  You may need to install them manually")

    # Step 7: Check CUDA
    current_step += 1
    print_step(current_step, total_steps, "Checking CUDA Support")
    cuda_available = check_cuda()

    # Step 8: Create sample config
    current_step += 1
    print_step(current_step, total_steps, "Creating Sample Configuration")
    create_sample_config()

    # Final summary
    print_header("SETUP COMPLETE")

    print("✓ Setup completed successfully!\n")

    print("Next steps:")
    print("  1. Verify your system: python check_system.py")
    print("  2. Add your training data (PDFs) to the 'data' directory")
    print("  3. (Optional) Edit config_example.json to customize settings")
    print("  4. Start training: python train.py")

    if not cuda_available:
        print("\n⚠ WARNING: CUDA is not available!")
        print("  Training will be EXTREMELY slow on CPU")
        print("  Install CUDA-enabled PyTorch for GPU acceleration")

    print(f"\n{'='*60}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
