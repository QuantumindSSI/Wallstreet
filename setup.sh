#!/bin/bash
# Setup script for OpenBB + Alpaca Revenue Strategies

set -e

echo "🚀 Setting up OpenBB Revenue Strategies with Alpaca"
echo "=================================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "📍 Python version: $python_version"

# Create virtual environment if not exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    uv venv --python 3.11
fi

# Activate and install dependencies
echo "📦 Installing dependencies..."
source .venv/bin/activate
uv pip install -q alpaca-py python-dotenv

# Install OpenBB if not already
if ! python -c "import openbb" 2>/dev/null; then
    echo "📦 Installing OpenBB..."
    uv pip install -q openbb openbb-cli
    uv run openbb-build
fi

# Create .env from example
if [ ! -f ".env" ]; then
    echo "📝 Creating .env from template..."
    cp .env.example .env
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and add your Alpaca API keys!"
    echo "   Get them from: https://app.alpaca.markets/paper/dashboard/overview"
    echo ""
fi

# Create logs directory
mkdir -p logs

# Test Alpaca connection
echo "🔌 Testing Alpaca connection..."
if [ -f ".env" ]; then
    # Load .env properly (handle comments and spaces)
    set -a
    source .env 2>/dev/null || true
    set +a
    
    if [ -n "$ALPACA_API_KEY" ] && [ "$ALPACA_API_KEY" != "your_paper_api_key_here" ]; then
        python -c "
from alpaca_client import test_connection
test_connection()
" || echo "❌ Connection test failed - check your .env"
    else
        echo "⚠️  Skipping connection test - add API keys to .env first"
    fi
fi

# Test strategy runner
echo "🧪 Testing strategy runner (dry run)..."
python strategy_runner.py 2>&1 | head -50

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env with your Alpaca paper trading keys"
echo "2. Run: python strategy_runner.py"
echo "3. Check logs/ for execution logs"
echo ""
echo "To go live (REAL MONEY):"
echo "  1. Set ALPACA_LIVE=true in .env"
echo "  2. Set DRY_RUN=false in .env"
echo "  3. Fund your Alpaca live account"
echo "  4. Run: python strategy_runner.py"
echo ""
echo "Schedule with cron (daily at 9:30 AM ET):"
echo "  30 9 * * 1-5 cd /Users/oluwaferanmi/revenue && source .venv/bin/activate && python strategy_runner.py >> logs/cron.log 2>&1"