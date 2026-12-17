# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

#!/bin/bash
# SGLang TT-Metal Plugin Setup Script
# This script sets up SGLang with TT-Metal support
# Usage: ./setup_sglang_tt.sh [BASE_DIR]
#   BASE_DIR: Optional base directory (defaults to current directory)

set -e  # Exit on any error

# Configuration
BASE_DIR="${1:-$(pwd)}"
VENV_NAME="sglang-venv"
SGLANG_REPO="https://github.com/sgl-project/sglang.git"
# SGLang before 0.5.23 can run code from crafted .tar checkpoints (CVE-2026-15976).
# Keep SGLANG_REF at v0.5.23 or later; the torch pins in Step 3 must match
# python/pyproject_cpu.toml at this tag.
SGLANG_REF="v0.5.23"
SGLANG_MIN_VERSION="0.5.23"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Ensure we're in the base directory
cd "$BASE_DIR"
log_info "Using base directory: $BASE_DIR"

# ============================================================================
# Step 1: Clone SGLang repository
# ============================================================================
# An existing checkout is moved to SGLANG_REF rather than reused as-is, so an
# old clone cannot silently install a vulnerable SGLang.
if [ -d "sglang/.git" ]; then
    log_warn "sglang directory already exists, checking out $SGLANG_REF..."
    # Undo the pyproject.toml copies made by earlier runs of this script so the
    # checkout is not blocked by them; any other local change stops the script.
    for f in python/pyproject.toml sgl-kernel/pyproject.toml python/sglang/kernels/aot/pyproject.toml; do
        if git -C sglang ls-files --error-unmatch "$f" >/dev/null 2>&1; then
            git -C sglang checkout -q HEAD -- "$f"
        fi
    done
    git -C sglang fetch --depth 1 origin tag "$SGLANG_REF"
    git -C sglang checkout -q "$SGLANG_REF"
elif [ -d "sglang" ]; then
    log_error "$BASE_DIR/sglang exists but is not a git checkout; remove it and re-run"
    exit 1
else
    log_info "Cloning SGLang $SGLANG_REF..."
    git clone --depth 1 --branch "$SGLANG_REF" "$SGLANG_REPO"
fi

# ============================================================================
# Step 2: Create and activate virtual environment
# ============================================================================
VENV_PATH="$BASE_DIR/$VENV_NAME"

if [ -d "$VENV_PATH" ]; then
    log_warn "Virtual environment already exists at $VENV_PATH"
else
    log_info "Creating virtual environment..."
    python3 -m venv "$VENV_PATH" --upgrade-deps
fi

log_info "Activating virtual environment..."
source "$VENV_PATH/bin/activate"

# Verify we're in the venv
if [ "$VIRTUAL_ENV" != "$VENV_PATH" ]; then
    log_error "Failed to activate virtual environment"
    exit 1
fi

# ============================================================================
# Step 3: Install PyTorch CPU version (BEFORE SGLang)
# ============================================================================
log_info "Installing PyTorch CPU..."
pip install --upgrade pip setuptools
pip install 'torch==2.14.0+cpu' 'torchvision==0.29.0+cpu' 'torchaudio==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu

# ============================================================================
# Step 4: Install SGLang (CPU version)
# ============================================================================
log_info "Installing SGLang..."
cd "$BASE_DIR/sglang/python"
cp pyproject_cpu.toml pyproject.toml
pip install .

python3 - "$SGLANG_MIN_VERSION" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version

for dist in ("sglang-cpu", "sglang"):
    try:
        installed = version(dist)
        break
    except PackageNotFoundError:
        continue
else:
    sys.exit("SGLang is not installed")
if Version(installed) < Version(sys.argv[1]):
    sys.exit(f"SGLang {installed} is older than {sys.argv[1]} (CVE-2026-15976)")
print(f"SGLang {installed} installed")
PY

# ============================================================================
# Step 5: Install sgl-kernel (CPU version)
# ============================================================================
log_info "Installing sgl-kernel..."
cd "$BASE_DIR/sglang/python/sglang/kernels/aot"
cp pyproject_cpu.toml pyproject.toml
pip install .

# ============================================================================
# Step 6: Install Intel OpenMP
# ============================================================================
log_info "Installing Intel OpenMP..."
pip install intel-openmp

# Find libiomp5 location
IOMP_PATH=$(find "$VENV_PATH" -name "*iomp5*" 2>/dev/null | head -1)
if [ -n "$IOMP_PATH" ]; then
    IOMP_DIR=$(dirname "$IOMP_PATH")
    log_info "Found libiomp5 at: $IOMP_PATH"
else
    log_warn "libiomp5 not found in venv, checking system..."
    IOMP_PATH=$(find ~/.local -name "libiomp5.so" 2>/dev/null | head -1)
    if [ -n "$IOMP_PATH" ]; then
        IOMP_DIR=$(dirname "$IOMP_PATH")
        log_info "Found libiomp5 at: $IOMP_PATH"
    fi
fi

# ============================================================================
# Step 7: Install TT-SGLang Plugin dependencies
# ============================================================================
log_info "Installing TT-SGLang Plugin dependencies..."
pip install pytest
pip install 'llama-models==0.0.61'
pip install loguru --quiet

# ============================================================================
# Step 8: Install TT-SGLang Plugin (if exists)
# ============================================================================
TT_PLUGIN_PATHS=(
    "$BASE_DIR"
    "$BASE_DIR/sglang_tt_plugin"
    "$BASE_DIR/tt-sglang-plugin"
)

for plugin_path in "${TT_PLUGIN_PATHS[@]}"; do
    if [ -f "$plugin_path/setup.py" ] || [ -f "$plugin_path/pyproject.toml" ]; then
        log_info "Installing TT-SGLang Plugin from $plugin_path..."
        cd "$plugin_path"
        pip install -e .
        break
    fi
done

# ============================================================================
# Step 9: Create activation script with environment variables
# ============================================================================
ACTIVATE_SCRIPT="$BASE_DIR/activate_sglang_tt.sh"
log_info "Creating activation script at $ACTIVATE_SCRIPT..."

cat > "$ACTIVATE_SCRIPT" << EOF
#!/bin/bash
# SGLang TT-Metal Environment Activation Script
# Source this script to activate the environment:
#   source $ACTIVATE_SCRIPT

export BASE_DIR="$BASE_DIR"
export VENV_PATH="$VENV_PATH"

# Activate virtual environment
source "\$VENV_PATH/bin/activate"

# Set library paths
export LD_LIBRARY_PATH="\$VENV_PATH/lib:\$LD_LIBRARY_PATH"

# Optional: Set LD_PRELOAD for Intel OpenMP (uncomment if needed)
# export LD_PRELOAD="$IOMP_PATH"

# TT-Metal environment variables (set these as needed)
# export TT_METAL_HOME="/path/to/tt-metal"
# export PYTHONPATH="\$TT_METAL_HOME:\$PYTHONPATH"

echo "SGLang TT-Metal environment activated"
echo "  Base directory: \$BASE_DIR"
echo "  Virtual env: \$VENV_PATH"
echo "  Python: \$(which python3)"
EOF

chmod +x "$ACTIVATE_SCRIPT"

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "=============================================="
log_info "Setup complete!"
echo "=============================================="
echo ""
echo "To activate the environment, run:"
echo "  source $ACTIVATE_SCRIPT"
echo ""
echo "Or manually:"
echo "  source $VENV_PATH/bin/activate"
echo "  export LD_LIBRARY_PATH=\"$VENV_PATH/lib:\$LD_LIBRARY_PATH\""
echo ""
