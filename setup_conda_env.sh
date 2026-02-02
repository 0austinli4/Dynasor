#!/bin/bash
# Setup conda environment for Dynasor benchmarking

set -e

echo "========================================"
echo "Setting up Dynasor Benchmark Environment"
echo "========================================"
echo ""

# Load modules
echo "Loading modules..."
module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6

# Environment name
ENV_NAME="dynasor-benchmark"

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo ""
    echo "Environment '${ENV_NAME}' already exists."
    read -p "Do you want to remove and recreate it? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "Keeping existing environment. Exiting."
        exit 0
    fi
fi

# Create conda environment
echo ""
echo "Creating conda environment: ${ENV_NAME}"
conda create -n ${ENV_NAME} python=3.10 -y

# Activate environment
echo ""
echo "Activating environment..."
source activate ${ENV_NAME}

# Verify activation
if [[ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]]; then
    echo "ERROR: Failed to activate environment"
    exit 1
fi
echo "✓ Environment activated: $CONDA_DEFAULT_ENV"

# Install PyTorch with CUDA support
echo ""
echo "Installing PyTorch with CUDA 12.6..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install vLLM
echo ""
echo "Installing vLLM..."
pip install vllm==0.8.5.post1

# Install Dynasor
echo ""
echo "Installing Dynasor..."
cd /home/al2926/Dynasor
pip install -e .

# Install additional dependencies
echo ""
echo "Installing additional dependencies..."
pip install \
    openai \
    rich \
    prompt_toolkit \
    pydantic \
    datasets \
    tqdm \
    transformers \
    latex2sympy2 \
    word2number \
    accelerate \
    sentencepiece \
    protobuf \
    uvicorn \
    fastapi

# Install development tools
echo ""
echo "Installing development tools..."
pip install \
    jupyter \
    ipython \
    pandas \
    matplotlib \
    seaborn

# Verify installations
echo ""
echo "========================================"
echo "Verifying installations..."
echo "========================================"

# Check Python
python_version=$(python --version)
echo "✓ Python: $python_version"

# Check PyTorch and CUDA
echo ""
echo "Checking PyTorch and CUDA..."
python -c "
import torch
print(f'✓ PyTorch: {torch.__version__}')
print(f'✓ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✓ CUDA version: {torch.version.cuda}')
    print(f'✓ GPU: {torch.cuda.get_device_name(0)}')
else:
    print('⚠ WARNING: CUDA not available!')
"

# Check vLLM
echo ""
vllm_version=$(python -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "ERROR")
if [ "$vllm_version" != "ERROR" ]; then
    echo "✓ vLLM: $vllm_version"
else
    echo "✗ vLLM installation failed!"
fi

# Check Dynasor
echo ""
python -c "
try:
    import dynasor
    from dynasor.core.cot import openai_chat_completion_stream
    from dynasor.core.entropy import should_early_exit
    from dynasor.core.evaluator import math_equal
    print('✓ Dynasor: All core modules imported successfully')
except Exception as e:
    print(f'✗ Dynasor import failed: {e}')
    exit(1)
"

# Check other packages
echo ""
echo "Checking other packages..."
packages=("openai" "transformers" "datasets" "rich" "tqdm")
for pkg in "${packages[@]}"; do
    version=$(python -c "import $pkg; print($pkg.__version__)" 2>/dev/null || echo "ERROR")
    if [ "$version" != "ERROR" ]; then
        echo "✓ $pkg: $version"
    else
        echo "✗ $pkg: FAILED"
    fi
done

# Save environment info
echo ""
echo "Saving environment info..."
pip list > /home/al2926/Dynasor/environment_packages.txt
conda env export > /home/al2926/Dynasor/environment.yml

# Create activation script
echo ""
echo "Creating activation script..."
cat > /home/al2926/Dynasor/activate_env.sh << 'EOF'
#!/bin/bash
# Quick activation script for dynasor-benchmark environment

module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6
conda activate dynasor-benchmark

echo "Dynasor benchmark environment activated!"
echo "Python: $(python --version)"
echo "PyTorch CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
EOF

chmod +x /home/al2926/Dynasor/activate_env.sh

# Print summary
echo ""
echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "Environment: ${ENV_NAME}"
echo "Location: $(conda env list | grep ${ENV_NAME} | awk '{print $2}')"
echo ""
echo "To activate this environment in the future:"
echo "  module purge"
echo "  module load anaconda3/2024.6"
echo "  module load cudatoolkit/12.6"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Or simply run:"
echo "  source activate_env.sh"
echo ""
echo "Next steps:"
echo "  1. Test setup: ./check_setup.sh"
echo "  2. Test server: python test_dynasor_server.py"
echo "  3. Run benchmark: sbatch slurm_dynasor_benchmark.sh"
echo ""
echo "Package list saved to: environment_packages.txt"
echo "Environment export saved to: environment.yml"
echo "========================================"
