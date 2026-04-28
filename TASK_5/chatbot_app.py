#!/usr/bin/env python3
"""
Mental Health Support Chatbot Interface

A Streamlit-based interface for testing the fine-tuned mental health chatbot.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# Page configuration
st.set_page_config(
    page_title="Mental Health Support Chatbot",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for better appearance
st.markdown("""
<style>
.chat-message {
    padding: 1rem;
    border-radius: 0.5rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: flex-start;
}
.chat-message.user {
    background-color: #e3f2fd;
    justify-content: flex-end;
}
.chat-message.bot {
    background-color: #f3e5f5;
    justify-content: flex-start;
}
.chat-message .avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    margin-right: 1rem;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
}
.chat-message .content {
    flex: 1;
}
.warning-box {
    background-color: #fff3cd;
    border: 1px solid #ffeaa7;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

class MentalHealthChatbot:
    def __init__(self, model_path="./mental_health_chatbot"):
        """Initialize the chatbot with the fine-tuned model."""
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        """Load the fine-tuned model and tokenizer."""
        try:
            if os.path.exists(self.model_path):
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path)

                # Set padding token
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                st.success("✅ Model loaded successfully!")
            else:
                st.error(f"❌ Model not found at {self.model_path}. Please run fine-tuning first.")
                return False
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            return False
        return True

    def generate_response(self, user_input, max_length=100, temperature=0.7):
        """Generate a response to user input."""
        if not self.model or not self.tokenizer:
            return "I'm sorry, but I'm not properly loaded yet. Please check the model path."

        try:
            # Format input as a conversation
            prompt = f"User: {user_input}\nAssistant:"

            # Tokenize input and include attention mask
            inputs = self.tokenizer(prompt, return_tensors="pt")

            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=inputs['input_ids'].shape[1] + max_length,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )

            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract only the generated part after the prompt
            response = response[len(prompt):].strip()

            # Clean up response
            if response:
                # Remove any trailing incomplete sentences
                sentences = response.split('.')
                if len(sentences) > 1:
                    response = '.'.join(sentences[:-1]) + '.'
                else:
                    response = sentences[0] + '.'

            return response if response else "I'm here to listen. How are you feeling?"

        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"

def main():
    st.title("🧠 Mental Health Support Chatbot")
    st.markdown("*A compassionate AI companion for emotional wellness*")

    # Disclaimer
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ Important Disclaimer:</strong> This chatbot is not a substitute for professional mental health care.
    If you're experiencing a mental health crisis, please contact a qualified professional or emergency services immediately.
    </div>
    """, unsafe_allow_html=True)

    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = MentalHealthChatbot()

    # Model status
    if st.session_state.chatbot.model is None:
        st.error("Model not loaded. Please ensure the fine-tuned model exists.")
        return

    # Chat interface
    st.subheader("💬 Let's Talk")

    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.container():
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-message user">
                    <div class="content">{message["content"]}</div>
                    <div class="avatar">👤</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message bot">
                    <div class="avatar">🤖</div>
                    <div class="content">{message["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

    # User input
    with st.form(key='chat_form'):
        user_input = st.text_area(
            "Share what's on your mind:",
            height=100,
            placeholder="I'm feeling stressed about work..."
        )
        submit_button = st.form_submit_button("Send Message")

    if submit_button and user_input.strip():
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Generate bot response
        with st.spinner("Thinking..."):
            bot_response = st.session_state.chatbot.generate_response(user_input)

        # Add bot response to history
        st.session_state.messages.append({"role": "bot", "content": bot_response})

        # Rerun to update chat display
        st.rerun()

    # Clear chat button
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("""
    **About this chatbot:**
    - Fine-tuned on empathetic dialogue data
    - Designed to provide supportive responses
    - Always prioritize professional help for serious concerns
    """)

if __name__ == "__main__":
    main()