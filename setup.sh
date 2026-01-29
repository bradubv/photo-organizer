#!/bin/bash
# Setup script for Photo Organizer

echo "========================================="
echo "Photo Organizer Setup"
echo "========================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing Python dependencies..."
echo "(This may take several minutes, especially for dlib)"
pip install -r requirements.txt

# Create directories
echo ""
echo "Creating required directories..."
mkdir -p faces
mkdir -p unknown_faces

# Copy config template
if [ ! -f config.yaml ]; then
    echo ""
    echo "Config file created: config.yaml"
    echo "Please edit config.yaml to set your source and destination folders"
else
    echo ""
    echo "Config file already exists: config.yaml"
fi

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Edit config.yaml to set your photo folders"
echo "2. Add training photos to faces/ folder (see README.md)"
echo "3. Activate the virtual environment: source venv/bin/activate"
echo "4. Run the organizer: python main.py"
echo ""
