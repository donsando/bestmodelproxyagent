#!/bin/bash
# =============================================================================
# Enrutador Inteligente de Prompts — Fresh Install Script
# Target: MacBook Air M4 (Apple Silicon) — macOS
# =============================================================================

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- 1. Check Homebrew ---
if ! command -v brew &>/dev/null; then
    info "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Add to PATH for Apple Silicon
    eval "$(/opt/homebrew/bin/brew shellenv)"
else
    info "Homebrew found: $(brew --version | head -1)"
fi

# --- 2. Install uv (modern Python manager) ---
if ! command -v uv &>/dev/null; then
    info "Installing uv..."
    brew install uv
else
    info "uv found: $(uv --version)"
fi

# --- 3. Create virtualenv with Python 3.13 ---
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    info "Creating virtual environment with Python 3.13..."
    uv venv --python 3.13
else
    info "Virtual environment already exists."
fi

# --- 4. Install dependencies ---
info "Installing Python dependencies..."
uv pip install -r requirements.txt

# --- 5. Create data directory ---
mkdir -p data

# --- 6. Check for API keys ---
echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""

if [ -z "$ANTHROPIC_API_KEY" ]; then
    warn "ANTHROPIC_API_KEY is not set."
    echo "  Set it with: export ANTHROPIC_API_KEY=\"sk-ant-...\""
fi

if [ -z "$DEEPSEEK_API_KEY" ]; then
    warn "DEEPSEEK_API_KEY is not set."
    echo "  Set it with: export DEEPSEEK_API_KEY=\"sk-...\""
fi

echo ""
info "To start the router:"
echo "  source .venv/bin/activate"
echo "  python server.py"
echo ""
info "Router will be available at: http://localhost:6389"
echo ""
