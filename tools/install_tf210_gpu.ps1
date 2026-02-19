# PowerShell script to install TensorFlow 2.10 with GPU support on Windows
# Requires Python 3.10 or 3.11 (NOT 3.13)

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "TensorFlow 2.10 GPU Installation Guide" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

Write-Host "`n[INFO] This script will help you install TensorFlow 2.10 with GPU support" -ForegroundColor Yellow
Write-Host "[INFO] TensorFlow 2.10 is the last version with Windows GPU support" -ForegroundColor Yellow
Write-Host "[INFO] You need Python 3.10 or 3.11 (NOT 3.13)" -ForegroundColor Yellow

Write-Host "`n[STEP 1] Check Python version..." -ForegroundColor Green
$pythonVersion = python --version 2>&1
Write-Host "Current Python: $pythonVersion"

$versionMatch = $pythonVersion -match "Python (\d+)\.(\d+)"
if ($versionMatch) {
    $major = [int]$matches[1]
    $minor = [int]$matches[2]
    
    if ($major -eq 3 -and ($minor -eq 10 -or $minor -eq 11)) {
        Write-Host "[OK] Python version is compatible!" -ForegroundColor Green
    } else {
        Write-Host "[ERROR] Python 3.10 or 3.11 required!" -ForegroundColor Red
        Write-Host "Current version: $major.$minor" -ForegroundColor Red
        Write-Host "`nPlease install Python 3.11 from: https://www.python.org/downloads/" -ForegroundColor Yellow
        exit 1
    }
} else {
    Write-Host "[WARNING] Could not parse Python version" -ForegroundColor Yellow
}

Write-Host "`n[STEP 2] Install CUDA Toolkit 11.2..." -ForegroundColor Green
Write-Host "Download from: https://developer.nvidia.com/cuda-11-2-0-download-archive" -ForegroundColor Yellow
Write-Host "Or use conda: conda install -c conda-forge cuda-toolkit=11.2" -ForegroundColor Yellow

Write-Host "`n[STEP 3] Install cuDNN 8.1.0..." -ForegroundColor Green
Write-Host "Download from: https://developer.nvidia.com/cudnn" -ForegroundColor Yellow
Write-Host "Or use conda: conda install -c conda-forge cudnn=8.1.0" -ForegroundColor Yellow

Write-Host "`n[STEP 4] Install TensorFlow 2.10..." -ForegroundColor Green
Write-Host "Run: pip install tensorflow==2.10.0" -ForegroundColor Yellow

Write-Host "`n[STEP 5] Verify GPU detection..." -ForegroundColor Green
Write-Host "Run: python -c `"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))`"" -ForegroundColor Yellow

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "Alternative: Use WSL2 for latest TensorFlow with GPU" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
