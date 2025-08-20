#!/bin/bash

# YOLO Unknown Synth Dataset Generator Setup Script

set -e

echo "Setting up YOLO Unknown Synth environment..."

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA 12.9 support
echo "Installing PyTorch with CUDA 12.9 support..."
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu129

# Install other requirements
echo "Installing other dependencies..."
pip install -r requirements.txt

# Verify installation
echo "Verifying installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import diffusers; print(f'Diffusers version: {diffusers.__version__}')"
python -c "import ultralytics; print(f'Ultralytics version: {ultralytics.__version__}')"

echo "Setup complete! Activate the environment with: source .venv/bin/activate"