#!/usr/bin/env python3
"""
Mental Health Support Chatbot - Quick Demo Version

A simplified version that uses a pre-trained model for immediate testing.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

class QuickMentalHealthChatbot:
    def __init__(self, model_name="distilgpt2"):
        """Initialize the chatbot with a pre-trained model."""
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        """Load the pre-trained model and tokenizer."""
        try:
            print(f"Loading {self.model_name} model...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

            # Set padding token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False

    def generate_response(self, user_input, max_length=100, temperature=0.7):
        """Generate a response to user input."""
        if not self.model or not self.tokenizer:
            return "I'm sorry, but I'm not properly loaded yet."

        try:
            # Create empathetic context
            empathetic_prompts = [
                "I understand you're going through a difficult time. ",
                "It sounds like you're feeling ",
                "I'm here to listen. ",
                "That must be really challenging. ",
                "Your feelings are valid. "
            ]

            # Choose a random empathetic starter
            import random
            starter = random.choice(empathetic_prompts)

            # Format input
            prompt = f"Context: {user_input}\n{starter}"

            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")

            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length + len(inputs[0]),
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )

            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract only the generated part
            response = response[len(prompt):].strip()

            # Clean up response
            if response:
                # Remove any trailing incomplete sentences
                sentences = response.split('.')
                if len(sentences) > 1:
                    response = '.'.join(sentences[:-1]) + '.'
                else:
                    response = sentences[0] + '.'

            # Add empathetic ending if response is too short
            if len(response) < 20:
                response += " Remember that professional help is always available if you need it."

            return response if response else "I'm here to listen. How are you feeling?"

        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"

def main():
    print("\n" + "="*60)
    print("🧠 Mental Health Support Chatbot - Quick Demo")
    print("="*60)
    print("This is a demo using a pre-trained model.")
    print("For full empathetic training, run: python fine_tune.py")
    print("-"*60)

    # Initialize chatbot
    chatbot = QuickMentalHealthChatbot()

    if not chatbot.model:
        print("Failed to load model. Please check your setup.")
        return

    print("\n🤖 I'm here to listen and provide supportive responses.")
    print("Type 'quit' to exit, 'help' for guidance.")
    print("-"*50)

    while True:
        try:
            user_input = input("\n👤 You: ").strip()

            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n🤖 Chatbot: Take care of yourself. Remember, professional help is always available if needed.")
                break

            if user_input.lower() == 'help':
                print("\n🤖 Available commands:")
                print("  'quit' - Exit the chat")
                print("  'help' - Show this help")
                print("  Or just share what's on your mind!")
                continue

            if not user_input:
                continue

            # Generate response
            print("\n🤖 Thinking...")
            response = chatbot.generate_response(user_input)
            print(f"\n🤖 Chatbot: {response}")

        except KeyboardInterrupt:
            print("\n\n🤖 Chatbot: Goodbye! Take care.")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    main()