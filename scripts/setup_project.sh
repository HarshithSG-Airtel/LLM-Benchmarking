# LLM-Benchmarking Project Setup Script
# One-command setup: clones repos, downloads data, creates all venvs

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "============================================================"
echo "LLM-Benchmarking Project Setup"
echo "============================================================"
echo ""
echo "Root: $ROOT"
echo ""

# Step 1: Verify vendored sub-repos (they are committed in this repo)
echo "============================================================"
echo "Step 1: Verifying vendored sub-repositories..."
echo "============================================================"

for repo in gpqa HELMET gorilla MMLU-Pro mm_telco; do
    if [ ! -d "$ROOT/$repo" ]; then
        echo "  ERROR: $repo/ is missing. It should be part of this repository." >&2
        exit 1
    fi
    echo "  $repo/ present"
done

echo "  Done!"
echo ""

# Step 2: Download HELMET datasets
echo "============================================================"
echo "Step 2: Downloading HELMET datasets (~34 GB)..."
echo "============================================================"

cd "$ROOT/HELMET"
if [ ! -d "data/kilt" ] || [ ! -d "data/ruler" ]; then
    echo "  Running download_data.sh..."
    bash scripts/download_data.sh
else
    echo "  Data already exists, skipping download..."
fi
cd "$ROOT"
echo "  Done!"
echo ""

# Step 3: Create venvs
echo "============================================================"
echo "Step 3: Creating venvs (this may take 30-60 min)..."
echo "============================================================"

bash "$SCRIPT_DIR/setup_venvs.sh"
echo ""

# Step 4: Create .env.local if missing
echo "============================================================"
echo "Step 4: Setting up credentials..."
echo "============================================================"

if [ ! -f "$ROOT/.env.local" ]; then
    echo "  .env.local not found. Creating template..."
    cat > "$ROOT/.env.local" << 'EOF'
VLLM_API_KEY=your_vllm_api_key_here
HF_TOKEN=your_huggingface_token_here
EOF
    echo "  Edit .env.local with your API keys before running benchmarks."
    echo ""
    echo "  IMPORTANT: Update .env.local with your actual API keys!"
else
    echo "  .env.local exists, skipping..."
fi
echo ""

echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "To run benchmarks:"
echo "  cd $ROOT && make run-all-benchmarks"
echo ""
echo "To verify vLLM connection:"
echo "  cd $ROOT && make list-models"
echo ""
echo "To run individual benchmarks:"
echo "  make run-ruler"
echo "  make run-helmet"
echo "  make run-bfcl"
echo "  make run-mmlu"
echo "  make run-gpqa"
echo "  make run-ttft"
echo "  make run-mm-telco"
echo ""
echo "Next steps:"
echo "  1. Edit .env.local with your API keys"
echo "  2. Run: make run-all-benchmarks"
echo "============================================================"