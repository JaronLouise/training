# 🚀 WSL2 Setup - Start Here!

## Quick Start Guide

Follow these steps to set up WSL2 with CUDA for GPU-accelerated TensorFlow training.

## Step 1: Install WSL2 (5 minutes)

### Open PowerShell as Administrator

1. Press `Windows Key + X`
2. Select "Windows PowerShell (Admin)" or "Terminal (Admin)"
3. Run this command:

```powershell
wsl --install
```

### Restart Your Computer

After the installation completes, restart your computer when prompted.

### Set Up Ubuntu

After restart, Ubuntu will launch automatically:
- Create a username (lowercase, no spaces)
- Set a password (you won't see characters as you type)

## Step 2: Install CUDA in WSL2 (10 minutes)

### Open Ubuntu Terminal

1. Open Ubuntu from Start menu, or
2. Type `wsl` in PowerShell

### Run CUDA Installation

Copy and paste these commands one by one:

```bash
# Update system
sudo apt update
sudo apt upgrade -y

# Install CUDA (this may take a few minutes)
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda-repo-wsl-ubuntu-12-4-local_12.4.0-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-12-4-local_12.4.0-1_amd64.deb
sudo cp /var/cuda-repo-wsl-ubuntu-12-4-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda

# Add CUDA to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verify CUDA
nvcc --version
```

You should see CUDA version information.

## Step 3: Install TensorFlow with GPU (5 minutes)

### Run the Quick Setup Script

In Ubuntu terminal, navigate to your training directory and run:

```bash
# Copy the setup script to WSL2
cp /mnt/c/Users/Jaron/Downloads/training/wsl2_quick_setup.sh ~/
chmod +x ~/wsl2_quick_setup.sh
~/wsl2_quick_setup.sh
```

Or manually:

```bash
# Install Python 3.11
sudo apt install python3.11 python3.11-venv python3-pip -y

# Create virtual environment
cd ~
mkdir -p tensorflow-gpu
cd tensorflow-gpu
python3.11 -m venv venv
source venv/bin/activate

# Install TensorFlow with GPU
pip install --upgrade pip
pip install tensorflow[and-cuda]

# Install other packages
pip install numpy pandas scikit-learn matplotlib seaborn opencv-python

# Verify GPU
python3 -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

You should see your GPU listed!

## Step 4: Run Your Training (2 minutes)

### Navigate to Training Directory

```bash
cd /mnt/c/Users/Jaron/Downloads/training
```

Or copy to WSL2 for better performance:

```bash
cp -r /mnt/c/Users/Jaron/Downloads/training ~/training
cd ~/training
```

### Activate Environment and Run

```bash
source ~/tensorflow-gpu/venv/bin/activate
pip install -r requirements.txt  # Install any missing packages
python stage1_simple.py
```

## ✅ Success Indicators

You'll know it's working when you see:
- `[OK] GPU configured: /physical_device:GPU:0`
- Much faster training times
- GPU utilization in Task Manager (Windows)

## 📚 Full Documentation

For detailed information, see:
- `WSL2_CUDA_SETUP.md` - Complete setup guide
- `GPU_SOLUTIONS.md` - All GPU options

## 🆘 Troubleshooting

### GPU Not Detected?

1. Check NVIDIA driver in Windows:
   ```powershell
   nvidia-smi
   ```

2. Verify CUDA in WSL2:
   ```bash
   nvcc --version
   ```

3. Check TensorFlow GPU:
   ```bash
   python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```

### Need Help?

- Make sure NVIDIA driver is up to date in Windows
- Ensure WSL2 is using version 2 (not WSL1)
- Check that CUDA installed successfully

## 🎯 Quick Commands Reference

**Activate environment:**
```bash
source ~/tensorflow-gpu/venv/bin/activate
```

**Deactivate:**
```bash
deactivate
```

**Check GPU:**
```bash
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**Exit WSL2:**
```bash
exit
```

Good luck! 🚀
