#!/bin/sh
# The 9 strip U-Nets (3 schemes x 3 seeds), seed by seed so partial results stay balanced.
# Run from the repository root with the environment active. Stops at the first failed run.
set -e
for seed in 0 1 2; do
  for scheme in honest leaky_tiles leaky_overlap; do
    echo "=== $scheme seed $seed $(date)"
    python scripts/train/train_unet.py $scheme $seed
  done
done
echo "=== all done $(date)"
