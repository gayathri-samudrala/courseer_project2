# CUDA-NPP Batch Image Processor

## Overview
A C++/CUDA command-line application that performs GPU-accelerated batch image processing on grayscale PGM images using **NVIDIA Performance Primitives (NPP)** and custom CUDA kernels. Developed as the Capstone Project for the *GPU Programming Specialization*.

## Features
- **Sobel Edge Detection** (`nppiFilterSobelHoriz_8u_C1R`)
- **Gaussian Blur (5x5)** (`nppiFilterGauss_8u_C1R`)
- **Custom CUDA Brightness Kernel** (`BrightenKernel`)
- **CLI Argument Parsing** for input/output directories, filter selection, and CSV metrics logging
- **Google C++ Style Guide** compliant codebase with strict CUDA/NPP error checking

## Prerequisites
- NVIDIA GPU with CUDA Toolkit installed (`nvcc`, NPP libraries)
- `g++` with C++17 support
- `make` and `python3` (for synthetic test data generation in `run.sh`)

## Build & Run
```bash
chmod +x run.sh
./run.sh
```

Or run manually with custom CLI arguments:
```bash
make
./bin/image_processor --input data/input --output data/output --filter sobel --log logs/metrics.csv
```

## Proof of Execution
After running `./run.sh`, inspect:
- `data/output/` for processed before/after images
- `logs/*.csv` for per-image GPU execution times
