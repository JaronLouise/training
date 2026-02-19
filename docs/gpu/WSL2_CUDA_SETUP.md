# WSL2 + CUDA Setup Guide for TensorFlow GPU

This guide will help you set up WSL2 (Windows Subsystem for Linux 2) with CUDA support to use your NVIDIA GPU with TensorFlow.

## Prerequisites

- Windows 10 version 19044 or higher, or Windows 11
- NVIDIA GPU (you have RTX 4050 ✅)
- NVIDIA driver 510.00 or higher (check with `nvidia-smi`)

## Step 1: Install WSL2

### 1.1 Enable WSL2 Feature

Open PowerShell as Administrator and run:

```powershell
wsl --install
```

This will:
- Enable WSL feature
- Install Ubuntu (default Linux distribution)
- Set WSL2 as default version

### 1.2 Restart Your Computer

After installation, restart your computer when prompted.

### 1.3 Set Up Ubuntu

After restart, Ubuntu will launch automatically. You'll need to:
1. Create a username (lowercase, no spaces)
2. Set a password (you won't see characters as you type)

## Step 2: Install NVIDIA CUDA in WSL2

### 2.1 Update Ubuntu

Open Ubuntu (or WSL terminal) and run:

```bash
sudo apt update
sudo apt upgrade -y
```

### 2.2 Install CUDA Toolkit

NVIDIA provides CUDA for WSL2. Install it:

```bash
# Download and install CUDA toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda-repo-wsl-ubuntu-12-4-local_12.4.0-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-12-4-local_12.4.0-1_amd64.deb
sudo cp /var/cuda-repo-wsl-ubuntu-12-4-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda
```

### 2.3 Add CUDA to PATH

Add CUDA to your PATH in `~/.bashrc`:

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 2.4 Verify CUDA Installation

```bash
nvcc --version
```

You should see CUDA version information.

## Step 3: Install Python and TensorFlow in WSL2

### 3.1 Install Python 3.11

```bash
sudo apt install python3.11 python3.11-venv python3-pip -y
```

### 3.2 Create Virtual Environment

```bash
cd ~
mkdir tensorflow-gpu
cd tensorflow-gpu
python3.11 -m venv venv
source venv/bin/activate
```

### 3.3 Install TensorFlow with GPU Support

```bash
pip install --upgrade pip
pip install tensorflow[and-cuda]
```

This installs TensorFlow with CUDA support automatically.

### 3.4 Verify GPU Detection

```bash
python3 -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

You should see your GPU listed!

## Step 4: Transfer Your Training Files to WSL2

### 4.1 Access Windows Files from WSL2

Your Windows files are accessible at `/mnt/c/` in WSL2. For example:
- `C:\Users\Jaron\Downloads\training` → `/mnt/c/Users/Jaron/Downloads/training`

### 4.2 Copy Files to WSL2 (Optional)

You can either:
- Work directly from `/mnt/c/Users/Jaron/Downloads/training` (slower)
- Copy files to WSL2 home directory (faster):

```bash
cp -r /mnt/c/Users/Jaron/Downloads/training ~/training
cd ~/training
```

### 4.3 Install Required Packages

```bash
source ~/tensorflow-gpu/venv/bin/activate
pip install -r requirements.txt
```

## Step 5: Run Your Training Script

### 5.1 Navigate to Training Directory

```bash
cd ~/training  # or /mnt/c/Users/Jaron/Downloads/training
```

### 5.2 Activate Virtual Environment

```bash
source ~/tensorflow-gpu/venv/bin/activate
```

### 5.3 Run Training

```bash
python stage1_simple.py
```

You should now see:
- `[OK] GPU configured: /physical_device:GPU:0`
- Much faster training times!

## Troubleshooting

### GPU Not Detected

1. **Check NVIDIA driver in Windows:**
   ```powershell
   nvidia-smi
   ```
   Should show your RTX 4050

2. **Check CUDA in WSL2:**
   ```bash
   nvcc --version
   ```

3. **Verify TensorFlow GPU:**
   ```bash
   python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```

### Performance Issues

- Copy files to WSL2 filesystem (not `/mnt/c/`) for better I/O performance
- Ensure you're using the virtual environment with GPU TensorFlow

### CUDA Installation Issues

If CUDA installation fails:
- Make sure you have the latest NVIDIA driver in Windows
- Try installing CUDA 11.8 instead (compatible with TensorFlow 2.10)

## Quick Reference

**Access WSL2:** Open Ubuntu from Start menu or run `wsl` in PowerShell

**Activate Environment:**
```bash
source ~/tensorflow-gpu/venv/bin/activate
```

**Deactivate Environment:**
```bash
deactivate
```

**Exit WSL2:**
```bash
exit
```

## Next Steps

After setup:
1. Verify GPU is detected
2. Run your training script
3. Monitor GPU usage with `nvidia-smi` (in Windows PowerShell)

Enjoy GPU-accelerated training! 🚀
