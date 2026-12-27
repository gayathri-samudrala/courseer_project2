#!/usr/bin/env bash
set -e

mkdir -p data/input data/output logs bin

# Generate 20 synthetic 1024x1024 PGM test images if none exist
if [ -z "$(ls -A data/input/*.pgm 2>/dev/null)" ]; then
  echo "Generating 20 synthetic 1024x1024 test images..."
  python3 - <<'EOF'
import os
os.makedirs("data/input", exist_ok=True)
w, h = 1024, 1024
for idx in range(20):
    with open(f"data/input/test_{idx:02d}.pgm", "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        row = bytes([(x * (idx + 1)) % 256 for x in range(w)])
        f.write(row * h)
EOF
fi

echo "Building project..."
make

echo "Running Sobel filter batch..."
./bin/image_processor --input data/input --output data/output --filter sobel --log logs/sobel_metrics.csv

echo "Running Gaussian filter batch..."
./bin/image_processor --input data/input --output data/output --filter gauss --log logs/gauss_metrics.csv

echo "Running Brighten CUDA kernel batch..."
./bin/image_processor --input data/input --output data/output --filter brighten --delta 40 --log logs/brighten_metrics.csv

echo "All runs complete. Metrics saved to logs/"
