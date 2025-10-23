# LLM Training Pipeline - Automated Setup Script
# PowerShell setup for Windows

param(
    [switch]$SkipVenv,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

# Colors for output
function Write-Header {
    param([string]$Text)
    Write-Host "`n$('='*60)" -ForegroundColor Cyan
    Write-Host "  $Text" -ForegroundColor Cyan
    Write-Host "$('='*60)`n" -ForegroundColor Cyan
}

function Write-Step {
    param([int]$StepNum, [int]$TotalSteps, [string]$Text)
    Write-Host "`n[$StepNum/$TotalSteps] $Text" -ForegroundColor Yellow
    Write-Host "$('-'*60)" -ForegroundColor Yellow
}

function Write-Success {
    param([string]$Text)
    Write-Host "  ✓ $Text" -ForegroundColor Green
}

function Write-Error {
    param([string]$Text)
    Write-Host "  ✗ $Text" -ForegroundColor Red
}

function Write-Warning {
    param([string]$Text)
    Write-Host "  ⚠ $Text" -ForegroundColor Yellow
}

function Test-Command {
    param([string]$Command)
    try {
        Get-Command $Command -ErrorAction Stop | Out-Null
        return $true
    }
    catch {
        return $false
    }
}

# Main setup process
Write-Header "LLM TRAINING PIPELINE - AUTOMATED SETUP"

$TotalSteps = 10
$CurrentStep = 0

# Step 1: Check Python
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Checking Python Installation"

if (-not (Test-Command "python")) {
    Write-Error "Python is not installed or not in PATH"
    Write-Host "`nPlease install Python 3.8+ from: https://www.python.org/downloads/"
    Write-Host "Make sure to check 'Add Python to PATH' during installation"
    exit 1
}

$PythonVersion = python --version
Write-Success "Found: $PythonVersion"

# Verify version is 3.8+
$VersionMatch = [regex]::Match($PythonVersion, "Python (\d+)\.(\d+)")
if ($VersionMatch.Success) {
    $Major = [int]$VersionMatch.Groups[1].Value
    $Minor = [int]$VersionMatch.Groups[2].Value

    if ($Major -lt 3 -or ($Major -eq 3 -and $Minor -lt 8)) {
        Write-Error "Python version too old. Need Python 3.8+"
        exit 1
    }
    Write-Success "Python version is compatible"
}

# Step 2: Check/Create Virtual Environment
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Setting Up Virtual Environment"

$VenvPath = "gse-venv"

if (-not $SkipVenv) {
    if (Test-Path $VenvPath) {
        if ($Force) {
            Write-Warning "Removing existing virtual environment..."
            Remove-Item -Recurse -Force $VenvPath
        }
        else {
            Write-Warning "Virtual environment already exists: $VenvPath"
            Write-Host "  Use -Force to recreate it, or -SkipVenv to use existing"
            $response = Read-Host "  Use existing environment? (Y/n)"
            if ($response -eq 'n') {
                Write-Host "`nExiting. Run with -Force to recreate environment."
                exit 0
            }
        }
    }

    if (-not (Test-Path $VenvPath)) {
        Write-Host "  Creating virtual environment: $VenvPath"
        python -m venv $VenvPath
        Write-Success "Virtual environment created"
    }

    # Activate virtual environment
    Write-Host "  Activating virtual environment..."
    & "$VenvPath\Scripts\Activate.ps1"
    Write-Success "Virtual environment activated"
}
else {
    Write-Warning "Skipping virtual environment (using system Python)"
}

# Step 3: Upgrade pip
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Upgrading pip"

python -m pip install --upgrade pip | Out-Null
Write-Success "pip upgraded to latest version"

# Step 4: Create directories
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Creating Directory Structure"

$Directories = @(
    "data",
    "models",
    "checkpoints",
    "logs",
    "outputs"
)

foreach ($Dir in $Directories) {
    if (-not (Test-Path $Dir)) {
        New-Item -ItemType Directory -Path $Dir | Out-Null
        Write-Success "Created: $Dir\"
    }
    else {
        Write-Host "  Already exists: $Dir\"
    }
}

# Step 5: Install PyTorch with CUDA
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Installing PyTorch with CUDA Support"

Write-Host "  This may take several minutes..."
Write-Host "  Installing PyTorch with CUDA 12.1 support..."

$TorchCmd = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
try {
    Invoke-Expression $TorchCmd
    Write-Success "PyTorch installed"
}
catch {
    Write-Warning "PyTorch installation encountered issues"
    Write-Host "  Error: $_"
    Write-Host "  Continuing anyway..."
}

# Step 6: Install other requirements
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Installing Other Dependencies"

Write-Host "  Installing transformers, PEFT, bitsandbytes, etc..."
Write-Host "  This may take several minutes..."

# Create temporary requirements without torch
$TempReqs = Get-Content requirements.txt | Where-Object {
    $_ -notmatch "^torch" -and $_ -notmatch "^#" -and $_.Trim() -ne ""
}
$TempReqsFile = "temp_requirements.txt"
$TempReqs | Set-Content $TempReqsFile

try {
    pip install -r $TempReqsFile
    Write-Success "Dependencies installed"
}
catch {
    Write-Warning "Some dependencies may not have installed correctly"
    Write-Host "  Error: $_"
}
finally {
    if (Test-Path $TempReqsFile) {
        Remove-Item $TempReqsFile
    }
}

# Step 7: Verify installation
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Verifying Installation"

$Packages = @(
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "datasets"
)

$AllOk = $true
foreach ($Package in $Packages) {
    try {
        $Version = python -c "import $Package; print($Package.__version__)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Success "$Package ($Version)"
        }
        else {
            throw
        }
    }
    catch {
        Write-Error "$Package - NOT INSTALLED"
        $AllOk = $false
    }
}

if (-not $AllOk) {
    Write-Warning "Some packages are missing. You may need to install them manually."
}

# Step 8: Check CUDA
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Checking CUDA Support"

try {
    $CudaCheck = python -c @"
import torch
if torch.cuda.is_available():
    print(f'CUDA {torch.version.cuda}')
    print(f'{torch.cuda.device_count()} GPU(s)')
    print(f'{torch.cuda.get_device_name(0)}')
else:
    print('NOT AVAILABLE')
"@

    if ($CudaCheck -match "NOT AVAILABLE") {
        Write-Warning "CUDA is not available"
        Write-Host "  Training will be VERY slow on CPU"
        Write-Host "  Install CUDA from: https://developer.nvidia.com/cuda-downloads"
    }
    else {
        Write-Success "CUDA is available"
        $CudaCheck -split "`n" | ForEach-Object {
            Write-Host "  $_"
        }
    }
}
catch {
    Write-Warning "Could not check CUDA status"
}

# Step 9: Create sample configuration
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Creating Sample Configuration"

$ConfigExample = @{
    MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
    NUM_EPOCHS = 3
    BATCH_SIZE = 4
    LEARNING_RATE = 0.0002
    MAX_SEQ_LENGTH = 2048
    LORA_R = 16
    LORA_ALPHA = 32
} | ConvertTo-Json

$ConfigExample | Set-Content "config_example.json"
Write-Success "Created config_example.json"
Write-Host "  Edit this file to customize training parameters"

# Step 10: Create README for data directory
$CurrentStep++
Write-Step $CurrentStep $TotalSteps "Creating Data Directory README"

$DataReadme = @"
# Training Data

Place your PDF files in this directory for training.

## Instructions:

1. Copy all your PDF files here (subdirectories are supported)
2. The training script will automatically:
   - Extract text from all PDFs
   - Split into training examples
   - Create train/validation split

## Supported formats:

- PDF files (.pdf)

## Example structure:

```
data/
├── manual1.pdf
├── manual2.pdf
├── procedures/
│   ├── safety.pdf
│   └── maintenance.pdf
└── specifications/
    └── equipment.pdf
```

## Tips:

- More data = better results
- Ensure PDFs are text-based (not scanned images)
- Remove any confidential information before training
"@

$DataReadme | Set-Content "data\README.md"
Write-Success "Created data\README.md"

# Final summary
Write-Header "SETUP COMPLETE"

Write-Success "Setup completed successfully!`n"

Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Verify your system:"
Write-Host "     python check_system.py`n"
Write-Host "  2. Add your training data (PDFs) to the 'data' directory`n"
Write-Host "  3. (Optional) Edit config_example.json to customize settings`n"
Write-Host "  4. Start training:"
Write-Host "     python train.py`n"

if (-not $SkipVenv) {
    Write-Host "IMPORTANT: Remember to activate the virtual environment before training:" -ForegroundColor Yellow
    Write-Host "  .\gse-venv\Scripts\Activate.ps1`n" -ForegroundColor Yellow
}

Write-Host "$('='*60)`n" -ForegroundColor Cyan

# Keep window open if run by double-clicking
if ([Environment]::UserInteractive -and [Environment]::GetCommandLineArgs().Count -eq 1) {
    Write-Host "Press any key to exit..."
    $null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
}
