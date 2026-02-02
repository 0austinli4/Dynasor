#!/bin/bash
# Quick setup verification script for Dynasor benchmarking

set -e

echo "========================================"
echo "Dynasor Setup Verification"
echo "========================================"
echo ""

# Check Python
echo "Checking Python..."
if command -v python &> /dev/null; then
    python_version=$(python --version)
    echo "✓ Python found: $python_version"
else
    echo "✗ Python not found"
    exit 1
fi

# Check GPU
echo ""
echo "Checking GPU..."
if command -v nvidia-smi &> /dev/null; then
    gpu_info=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)
    echo "✓ GPU found: $gpu_info"
else
    echo "✗ nvidia-smi not found (no GPU?)"
fi

# Check required packages
echo ""
echo "Checking Python packages..."
packages=("openai" "torch" "transformers" "dynasor" "tqdm" "rich")
for pkg in "${packages[@]}"; do
    if python -c "import $pkg" 2>/dev/null; then
        version=$(python -c "import $pkg; print(getattr($pkg, '__version__', 'unknown'))" 2>/dev/null || echo "unknown")
        echo "✓ $pkg ($version)"
    else
        echo "✗ $pkg not found"
        missing_packages="$missing_packages $pkg"
    fi
done

# Check dynasor commands
echo ""
echo "Checking Dynasor commands..."
commands=("dynasor-vllm" "dynasor-chat" "dynasor-openai")
for cmd in "${commands[@]}"; do
    if command -v $cmd &> /dev/null; then
        echo "✓ $cmd installed"
    else
        echo "✗ $cmd not found"
    fi
done

# Check data files
echo ""
echo "Checking benchmark data..."
data_dir="benchmark/TokenDeprivation/data"
datasets=("math500" "aime24" "amc23")
for dataset in "${datasets[@]}"; do
    if [ -f "$data_dir/$dataset/test.jsonl" ]; then
        count=$(wc -l < "$data_dir/$dataset/test.jsonl")
        echo "✓ $dataset dataset ($count problems)"
    else
        echo "✗ $dataset dataset not found"
    fi
done

# Check directories
echo ""
echo "Checking directories..."
dirs=("logs" "benchmark_results")
for dir in "${dirs[@]}"; do
    if [ ! -d "$dir" ]; then
        echo "  Creating $dir/"
        mkdir -p "$dir"
    fi
    echo "✓ $dir/ exists"
done

# Check scripts
echo ""
echo "Checking scripts..."
scripts=("slurm_dynasor_benchmark.sh" "benchmark_adaptive_compute.py" "test_dynasor_server.py")
for script in "${scripts[@]}"; do
    if [ -f "$script" ]; then
        if [ -x "$script" ]; then
            echo "✓ $script (executable)"
        else
            echo "⚠ $script (not executable, run: chmod +x $script)"
        fi
    else
        echo "✗ $script not found"
    fi
done

# Summary
echo ""
echo "========================================"
if [ -z "$missing_packages" ]; then
    echo "✓ Setup looks good!"
    echo ""
    echo "Next steps:"
    echo "  1. Test: python test_dynasor_server.py"
    echo "  2. Small run: python benchmark_adaptive_compute.py --start 0 --end 10"
    echo "  3. Full run: sbatch slurm_dynasor_benchmark.sh"
else
    echo "⚠ Some packages missing:$missing_packages"
    echo ""
    echo "Install with:"
    echo "  pip install$missing_packages"
fi
echo "========================================"
