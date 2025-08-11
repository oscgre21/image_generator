# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based AI image generation tool using the Hugging Face Qwen/Qwen-Image model, optimized for Apple Silicon (MPS) devices with CUDA/CPU fallback support.

## Development Commands

### Environment Setup
```bash
# Create and activate virtual environment using uv
uv venv -p 3.12
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### Running the Application
```bash
# Basic usage with default prompt
python qwen-image-mps.py

# Custom prompt and settings
python qwen-image-mps.py -p "your prompt here" -s 30 -a "1:1"

# Help and available options
python qwen-image-mps.py --help
```

### Testing Changes
Since there's no formal test suite, test changes by:
1. Running the script with default settings: `python qwen-image-mps.py`
2. Testing different device modes if available
3. Verifying generated images are saved with correct timestamps

## Architecture & Key Design Decisions

### Main Application (`qwen-image-mps.py`)
Single-file CLI application with:
- **Device Detection**: Automatically selects MPS > CUDA > CPU with appropriate dtype optimization
  - MPS: Uses `bfloat16` for stability
  - CUDA: Uses `float16` for performance  
  - CPU: Uses `float32` for compatibility
- **Fixed Seed**: Uses seed=195 for reproducibility, with CPU-based generator for MPS stability
- **Output Management**: Generates timestamped filenames to prevent overwrites
- **Quality Enhancement**: Applies positive conditioning automatically

### Critical Implementation Details
- Model: `Qwen/Qwen-Image` from Hugging Face
- Default resolution: 1664x928 (16:9 aspect ratio)
- Generator always uses CPU for MPS compatibility
- Images saved as PNG with timestamp format: `example-YYYYMMDD-HHMMSS.png`

### Dependencies
- Uses development version of diffusers from GitHub (not stable release)
- Core dependencies: torch, transformers, accelerate, safetensors
- No version pinning in requirements.txt

## Important Considerations

1. **No Testing Framework**: Changes must be manually tested by running the script
2. **No Linting/Formatting**: Follow existing code style in `qwen-image-mps.py`
3. **Device-Specific Logic**: Be careful when modifying device detection or dtype selection logic
4. **MPS Stability**: The CPU generator and bfloat16 dtype choices for MPS are intentional for stability