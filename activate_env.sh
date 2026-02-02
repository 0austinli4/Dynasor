#!/bin/bash
# Quick activation script for dynasor-benchmark environment

module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6
conda activate dynasor-benchmark

echo "Dynasor benchmark environment activated!"
echo "Python: $(python --version)"
echo "PyTorch CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
