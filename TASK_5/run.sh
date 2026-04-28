#!/usr/bin/env bash
# Quick test and run script for Mental Health Chatbot

echo "=== Mental Health Support Chatbot Setup ==="
echo

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please create one first."
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Check Python version
echo "Python version: $(python --version)"

# Test imports
echo "Testing imports..."
python -c "
try:
    import torch
    print('✅ PyTorch:', torch.__version__)
    import transformers
    print('✅ Transformers:', transformers.__version__)
    import streamlit
    print('✅ Streamlit:', streamlit.__version__)
    print('✅ All dependencies installed!')
except ImportError as e:
    print('❌ Missing dependency:', e)
    exit(1)
"

echo
echo "=== Dataset Information ==="
echo "Dataset: EmpatheticDialogues (Facebook AI)"
echo "Size: ~25,000 conversations"
echo "Emotions: 32 categories (joy, sadness, anger, fear, etc.)"
echo "✅ No manual download required - Hugging Face handles it automatically!"
echo

echo "=== Next Steps ==="
echo "1. Fine-tune the model: python fine_tune.py"
echo "2. Test with CLI: python chatbot_cli.py"
echo "3. Test with Web UI: streamlit run chatbot_app.py"
echo

echo "=== Training Time Estimates ==="
echo "• DistilGPT-2 on CPU: 2-4 hours"
echo "• DistilGPT-2 on GPU: 30-60 minutes"
echo "• GPT-Neo 125M on GPU: 1-2 hours"
echo

read -p "Do you want to start fine-tuning now? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Starting fine-tuning..."
    python fine_tune.py
else
    echo "Fine-tuning skipped. Run 'python fine_tune.py' when ready."
fi