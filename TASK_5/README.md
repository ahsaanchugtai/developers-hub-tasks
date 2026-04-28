# Mental Health Support Chatbot 🤖🧠

A compassionate AI chatbot fine-tuned on empathetic dialogues to provide supportive responses for stress, anxiety, and emotional wellness.

## ⚠️ Important Disclaimer

**This chatbot is NOT a substitute for professional mental health care.** It is designed as an educational tool and supplementary support system. If you're experiencing a mental health crisis, please contact qualified professionals or emergency services immediately.

## Features

- 🤗 Fine-tuned on Facebook AI's EmpatheticDialogues dataset
- 💬 Supportive and empathetic responses
- 🖥️ Command-line interface (CLI)
- 🌐 Web interface using Streamlit
- 🔄 Conversation memory and context awareness

## Project Structure

```
TASK_5/
├── fine_tune.py          # Model fine-tuning script
├── chatbot_app.py        # Streamlit web interface
├── chatbot_cli.py        # Command-line interface
├── requirements.txt      # Python dependencies
├── mental_health_chatbot/  # Fine-tuned model (created after training)
└── README.md            # This file
```

## Setup Instructions

### 1. Environment Setup

The project uses a virtual environment. If you need to create one:

```bash
python -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate     # On Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Dataset Download

**Do you need to download the dataset?** No manual download required! The Hugging Face `datasets` library will automatically download the EmpatheticDialogues dataset when you run the fine-tuning script.

The dataset contains:
- **25,000+ empathetic conversations**
- **32 emotion categories** (joy, sadness, anger, fear, etc.)
- **Real human dialogues** for authentic training

## Usage

### Step 1: Fine-Tune the Model

Run the fine-tuning script to train the chatbot:

```bash
python fine_tune.py
```

**Parameters:**
- `--model`: Base model (default: `distilgpt2`)
- `--output_dir`: Where to save the fine-tuned model (default: `./mental_health_chatbot`)

**Training Details:**
- **Base Model:** DistilGPT-2 (smaller, faster than GPT-2)
- **Training Time:** ~2-4 hours on CPU, ~30-60 minutes on GPU
- **Dataset:** EmpatheticDialogues (Facebook AI)
- **Epochs:** 3
- **Batch Size:** 4

### Step 2: Test the Chatbot

#### Option A: Web Interface (Recommended)

```bash
streamlit run chatbot_app.py
```

This opens a beautiful web interface in your browser where you can chat with the bot.

#### Option B: Command-Line Interface

```bash
python chatbot_cli.py
```

This provides a simple terminal-based chat interface.

## Model Details

### Base Models Supported

1. **DistilGPT-2** (Default) - Fast, lightweight
2. **GPT-Neo (125M)** - More capable, still manageable
3. **Mistral-7B** - Most capable but requires more resources

### Fine-Tuning Process

1. **Data Preparation:** Format conversations as context-emotion pairs
2. **Tokenization:** Convert text to model-compatible tokens
3. **Training:** Use Hugging Face Trainer with causal language modeling
4. **Optimization:** Mixed precision training, gradient accumulation

### Response Generation

- **Temperature:** 0.7 (balanced creativity vs coherence)
- **Top-p:** 0.9 (nucleus sampling)
- **Max Length:** 100 tokens per response
- **Context Window:** 512 tokens

## Skills Demonstrated

- ✅ **Model Fine-tuning with Hugging Face Transformers**
- ✅ **Emotional Tone Design for Safe Chatbots**
- ✅ **Conversation Modeling**
- ✅ **Deployment using CLI and Web Apps**

## Safety Features

- **Empathy-Focused Training:** Responses are designed to be supportive
- **Context Awareness:** Considers emotional context in responses
- **Error Handling:** Graceful degradation when model fails
- **Disclaimer Integration:** Clear warnings about professional help

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `fine_tune.py`
   - Use CPU training: `export CUDA_VISIBLE_DEVICES=""`

2. **Model Not Found**
   - Ensure fine-tuning completed successfully
   - Check `mental_health_chatbot/` directory exists

3. **Dataset Download Issues**
   - Check internet connection
   - The dataset is ~50MB, ensure sufficient disk space

4. **Streamlit Not Starting**
   - Ensure all dependencies are installed
   - Try `pip install --upgrade streamlit`

### Performance Tips

- **GPU Training:** Install CUDA and use GPU for faster training
- **Smaller Models:** Use DistilGPT-2 for resource-constrained environments
- **Batch Size:** Adjust based on your hardware (4-8 for most GPUs)

## Ethical Considerations

- **Bias Mitigation:** Training data includes diverse emotional experiences
- **Safety First:** All responses include professional help reminders
- **Transparency:** Clear documentation of model capabilities and limitations
- **Responsible AI:** Designed for supplementary support, not primary care

## Future Improvements

- [ ] Add more diverse training data
- [ ] Implement conversation memory across sessions
- [ ] Add emotion detection and personalized responses
- [ ] Integrate with professional referral systems
- [ ] Multi-language support

## License

This project is for educational purposes. Please respect the licenses of the underlying models and datasets.

## Contributing

Feel free to improve the chatbot while maintaining safety and ethical guidelines!

---

**Remember:** AI companions like this can provide support, but professional mental health care is essential for serious concerns. Take care of yourself! 💙