# Conda Environment Setup for Dynasor Benchmarking

## Quick Setup

```bash
# Run the setup script
./setup_conda_env.sh
```

This will:
- Load required modules (anaconda3/2024.6, cudatoolkit/12.6)
- Create `dynasor-benchmark` conda environment with Python 3.10
- Install PyTorch with CUDA 12.1 support
- Install vLLM 0.8.5.post1
- Install Dynasor and all dependencies
- Verify all installations
- Create activation script

**Time:** ~10-15 minutes

---

## Manual Setup (if needed)

```bash
# Load modules
module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6

# Create environment
conda create -n dynasor-benchmark python=3.10 -y
conda activate dynasor-benchmark

# Install PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install vLLM
pip install vllm==0.8.5.post1

# Install Dynasor
cd /home/al2926/Dynasor
pip install -e .

# Install additional dependencies
pip install openai rich prompt_toolkit pydantic datasets tqdm transformers \
    latex2sympy2 word2number accelerate sentencepiece protobuf uvicorn fastapi
```

---

## Activating the Environment

### Method 1: Quick activation script
```bash
source activate_env.sh
```

### Method 2: Manual activation
```bash
module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6
conda activate dynasor-benchmark
```

---

## Verifying Installation

```bash
# Activate environment
source activate_env.sh

# Run verification
./check_setup.sh

# Test server and adaptive compute
python test_dynasor_server.py
```

---

## What Gets Installed

### Core Dependencies
- **Python:** 3.10
- **PyTorch:** Latest with CUDA 12.1 support
- **vLLM:** 0.6.6.post1 (inference engine)
- **Dynasor:** Latest (installed from source)

### Python Packages
- **OpenAI:** API client for interfacing with vLLM
- **Transformers:** Tokenizers and model loading
- **Rich:** Terminal formatting
- **Datasets:** Dataset loading utilities
- **Tqdm:** Progress bars
- **FastAPI/Uvicorn:** Server infrastructure

### Math/Evaluation
- **latex2sympy2:** LaTeX to symbolic math
- **word2number:** Text number conversion
- **SymPy:** (via latex2sympy2) Symbolic mathematics

### Development Tools
- **Jupyter:** Notebooks for analysis
- **Pandas:** Data analysis
- **Matplotlib/Seaborn:** Visualization

---

## Environment Files

After setup, you'll have:

1. **`environment.yml`** - Full conda environment specification
   - Use: `conda env create -f environment.yml`

2. **`environment_packages.txt`** - Pip package list
   - Use: `pip install -r environment_packages.txt`

3. **`activate_env.sh`** - Quick activation script
   - Use: `source activate_env.sh`

---

## SLURM Integration

The SLURM script (`slurm_dynasor_benchmark.sh`) automatically:
1. Loads modules (anaconda3/2024.6, cudatoolkit/12.6)
2. Activates dynasor-benchmark environment
3. Verifies CUDA availability
4. Runs benchmark

No additional configuration needed!

---

## Troubleshooting

### CUDA Not Available

```bash
# Check CUDA module
module list

# Should show: cudatoolkit/12.6

# Test in Python
python -c "import torch; print(torch.cuda.is_available())"
```

**Fix:** Make sure cudatoolkit/12.6 is loaded before activating conda

### vLLM Installation Fails

```bash
# Check CUDA toolkit
nvcc --version

# Try with specific version
pip install vllm==0.6.6.post1 --no-cache-dir
```

### Import Errors

```bash
# Verify environment is activated
echo $CONDA_DEFAULT_ENV  # Should show: dynasor-benchmark

# Reinstall Dynasor
cd /home/al2926/Dynasor
pip install -e . --force-reinstall
```

### Module Load Errors

If `module load anaconda3/2024.6` fails:

```bash
# Check available versions
module avail anaconda

# Use available version
module load anaconda3/2024.10  # or whatever is available
```

---

## Updating Dependencies

### Update vLLM
```bash
conda activate dynasor-benchmark
pip install --upgrade vllm
```

### Update Dynasor
```bash
cd /home/al2926/Dynasor
git pull
pip install -e . --force-reinstall
```

### Update All Packages
```bash
conda activate dynasor-benchmark
pip list --outdated
pip install --upgrade <package_name>
```

---

## Recreating Environment

If you need to start fresh:

```bash
# Remove old environment
conda env remove -n dynasor-benchmark -y

# Run setup again
./setup_conda_env.sh
```

Or from saved environment:

```bash
# From environment.yml
conda env create -f environment.yml

# Then reinstall Dynasor
conda activate dynasor-benchmark
cd /home/al2926/Dynasor
pip install -e .
```

---

## Environment Locations

**Conda environments:** Typically in `~/.conda/envs/dynasor-benchmark/`

**Check location:**
```bash
conda env list | grep dynasor-benchmark
```

**Disk space:** Environment uses ~5-8 GB

---

## Using in Interactive Sessions

### Start interactive job
```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=64G --gres=gpu:1 --time=02:00:00
```

### Activate environment
```bash
source activate_env.sh
```

### Start server manually
```bash
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-prefix-caching \
    --port 8000
```

### Run benchmark (different terminal)
```bash
source activate_env.sh
python benchmark_adaptive_compute.py --start 0 --end 10
```

---

## Best Practices

1. **Always load modules first:**
   ```bash
   module purge
   module load anaconda3/2024.6 cudatoolkit/12.6
   ```

2. **Then activate conda:**
   ```bash
   conda activate dynasor-benchmark
   ```

3. **Verify CUDA before running:**
   ```bash
   python -c "import torch; assert torch.cuda.is_available()"
   ```

4. **Use prefix caching:**
   ```bash
   dynasor-vllm --enable-prefix-caching  # Critical for performance!
   ```

---

## Quick Reference

```bash
# Setup (once)
./setup_conda_env.sh

# Activate (every session)
source activate_env.sh

# Verify (when needed)
./check_setup.sh

# Test (before benchmark)
python test_dynasor_server.py

# Run benchmark
sbatch slurm_dynasor_benchmark.sh

# Monitor
tail -f logs/dynasor_bench_*.out
```

---

## Support

If you encounter issues:

1. Check `./check_setup.sh` output
2. Verify modules: `module list`
3. Check environment: `echo $CONDA_DEFAULT_ENV`
4. Test CUDA: `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`
5. Review logs: `logs/dynasor_bench_*.err`

---

*Last Updated: 2025-12-09*
