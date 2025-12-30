# Entropic Bridge Experiment - Windows Setup Script
# Run this in PowerShell (Administrator recommended)
# Usage: .\setup_windows.ps1

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Entropic Bridge Experiment - Windows Setup" -ForegroundColor Cyan  
Write-Host "=" * 60 -ForegroundColor Cyan

$PROJECT_DIR = $PSScriptRoot
$VENV_DIR = Join-Path $PROJECT_DIR "venv"
$MODELS_DIR = Join-Path $PROJECT_DIR "models"
$RESULTS_DIR = Join-Path $PROJECT_DIR "results"

# Create directories
Write-Host "`nCreating directories..." -ForegroundColor Green
New-Item -ItemType Directory -Force -Path $MODELS_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $RESULTS_DIR | Out-Null

# Check Python
Write-Host "`nChecking Python..." -ForegroundColor Green
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  Found: $pythonVersion" -ForegroundColor White
} catch {
    Write-Host "  Error: Python not found. Please install Python 3.10+" -ForegroundColor Red
    exit 1
}

# Create virtual environment
if (-not (Test-Path $VENV_DIR)) {
    Write-Host "`nCreating virtual environment..." -ForegroundColor Green
    python -m venv $VENV_DIR
}

# Activate virtual environment
Write-Host "`nActivating virtual environment..." -ForegroundColor Green
$activateScript = Join-Path $VENV_DIR "Scripts\Activate.ps1"
. $activateScript

# Upgrade pip
Write-Host "`nUpgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip

# Install dependencies
Write-Host "`nInstalling dependencies..." -ForegroundColor Green
pip install numpy scipy pandas rich sentence-transformers matplotlib seaborn huggingface-hub statsmodels

# Install llama-cpp-python with CUDA
Write-Host "`nInstalling llama-cpp-python with CUDA support..." -ForegroundColor Green
Write-Host "  Trying pre-built wheel for CUDA 12.1..." -ForegroundColor Yellow
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121

if ($LASTEXITCODE -ne 0) {
    Write-Host "  Trying CUDA 12.2..." -ForegroundColor Yellow
    pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu122
}

# Run diagnostics
Write-Host "`nRunning diagnostics..." -ForegroundColor Cyan
python main.py --test

Write-Host @"

========================================
SETUP COMPLETE - NEXT STEPS
========================================

1. Download a model (in this PowerShell window):

   # Smaller model for testing (~5GB):
   huggingface-cli download MaziyarPanahi/Meta-Llama-3.1-8B-Instruct-GGUF --include "*Q8_0.gguf" --local-dir ./models

   # Larger model for full experiment (~40GB):
   huggingface-cli download bartowski/Llama-3.3-70B-Instruct-GGUF --include "Llama-3.3-70B-Instruct-Q4_K_M.gguf" --local-dir ./models

2. Run the experiment:

   python main.py --model models/YOUR_MODEL.gguf --trials 20

3. Analyze results:

   python main.py --analyze results/experiment_XXXXXXXX.json

"@ -ForegroundColor White
