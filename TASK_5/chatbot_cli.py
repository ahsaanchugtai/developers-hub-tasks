#!/usr/bin/env python3
"""
Mental Health Support Chatbot - Command Line Interface

A simple CLI for testing the fine-tuned mental health chatbot.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import sys

class MentalHealthChatbotCLI:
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
                print("Loading model...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path)

                # Set padding token
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                print("✅ Model loaded successfully!")
                return True
            else:
                print(f"❌ Model not found at {self.model_path}. Please run fine-tuning first.")
                return False
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False

    def generate_response(self, user_input, max_length=100, temperature=0.7):
        """Generate a response to user input."""
        if not self.model or not self.tokenizer:
            return "I'm sorry, but I'm not properly loaded yet."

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

    def chat_loop(self):
        """Main chat loop."""
        print("\n" + "="*60)
        print("🧠 Mental Health Support Chatbot")
        print("="*60)
        print("I'm here to listen and provide supportive responses.")
        print("Type 'quit' or 'exit' to end the conversation.")
        print("Type 'clear' to start a new conversation.")
        print("-"*60)

        conversation_history = []

        while True:
            try:
                user_input = input("\n👤 You: ").strip()

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n🤖 Chatbot: Take care of yourself. Remember, professional help is always available if needed.")
                    break

                if user_input.lower() == 'clear':
                    conversation_history = []
                    print("\n🤖 Chatbot: Conversation cleared. How can I help you today?")
                    continue

                if not user_input:
                    continue

                # Add to history
                conversation_history.append(f"You: {user_input}")

                # Generate response
                print("\n🤖 Thinking...")
                response = self.generate_response(user_input)
                conversation_history.append(f"Chatbot: {response}")

                print(f"\n🤖 Chatbot: {response}")

            except KeyboardInterrupt:
                print("\n\n🤖 Chatbot: Goodbye! Take care.")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")

def main():
    print("Mental Health Support Chatbot - CLI")
    print("⚠️  Disclaimer: This is not a substitute for professional mental health care.")

    # Initialize chatbot
    chatbot = MentalHealthChatbotCLI()

    if chatbot.model is None:
        sys.exit(1)

    # Start chat loop
    chatbot.chat_loop()

if __name__ == "__main__":
    main()