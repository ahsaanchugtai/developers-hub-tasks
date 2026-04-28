#!/usr/bin/env python3
"""
Mental Health Support Chatbot Fine-Tuning Script

This script fine-tunes a small LLM (DistilGPT-2) on the EmpatheticDialogues dataset
to create a supportive chatbot for mental health conversations.
"""

import os
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
import argparse

def load_and_preprocess_data(max_train_samples=None):
    """Load and preprocess a dialogue dataset."""
    print("Loading dialogue dataset...")

    dataset = None
    for dataset_name in ["blended_skill_talk", "empathetic_dialogues", "daily_dialog"]:
        try:
            dataset = load_dataset(dataset_name)
            print(f"Using {dataset_name} dataset")
            break
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")

    if dataset is None:
        print("Using synthetic empathetic dialogue dataset...")
        return create_synthetic_dataset()

    train_data = dataset.get('train')
    val_data = dataset.get('validation')
    if val_data is None:
        split_data = train_data.train_test_split(test_size=0.2, seed=42)
        train_data = split_data['train']
        val_data = split_data['test']

    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")

    if max_train_samples is not None:
        train_data = train_data.select(range(min(max_train_samples, len(train_data))))
        print(f"Using {len(train_data)} train samples (limited)")

    return train_data, val_data

def create_synthetic_dataset(num_samples=50):
    """Create a larger synthetic dataset for demonstration purposes."""
    print(f"Creating synthetic empathetic dialogue dataset with {num_samples} samples...")

    # Expanded empathetic conversations
    base_conversations = [
        {
            'conv_id': '1',
            'situation': 'I lost my job today',
            'emotion': 'sadness',
            'utterance': ['I just got fired from my job.', 'That sounds really tough. I\'m sorry to hear that.', 'Yeah, I don\'t know what to do now.', 'It\'s completely understandable to feel lost right now. Have you thought about what support you might need?']
        },
        {
            'conv_id': '2',
            'situation': 'My partner broke up with me',
            'emotion': 'sadness',
            'utterance': ['My boyfriend just broke up with me.', 'I\'m really sorry you\'re going through this.', 'I feel so alone now.', 'Breakups can be incredibly painful. It\'s okay to grieve this loss.']
        },
        {
            'conv_id': '3',
            'situation': 'I have a big presentation tomorrow',
            'emotion': 'anxiety',
            'utterance': ['I\'m so nervous about my presentation tomorrow.', 'It\'s normal to feel anxious about important presentations.', 'What if I mess up?', 'Remember that everyone gets nervous. Take deep breaths and focus on what you know.']
        },
        {
            'conv_id': '4',
            'situation': 'I got a promotion at work',
            'emotion': 'joy',
            'utterance': ['I just got promoted at work!', 'That\'s wonderful news! Congratulations!', 'I\'m so excited but also scared.', 'It\'s great that you\'re excited. The nervousness is normal with big changes.']
        },
        {
            'conv_id': '5',
            'situation': 'My friend betrayed me',
            'emotion': 'anger',
            'utterance': ['My best friend lied to me about something important.', 'That sounds really hurtful and anger is a valid response.', 'I don\'t know if I can trust anyone now.', 'Betrayal can shake your trust in others. Give yourself time to process these feelings.']
        },
        {
            'conv_id': '6',
            'situation': 'I\'m feeling really stressed about work',
            'emotion': 'stress',
            'utterance': ['Work is overwhelming me right now.', 'I can understand how stressful work can be. What\'s causing you the most stress?', 'Everything feels like too much.', 'It\'s okay to feel overwhelmed. Let\'s break this down into smaller pieces.']
        },
        {
            'conv_id': '7',
            'situation': 'I can\'t sleep at night',
            'emotion': 'anxiety',
            'utterance': ['I haven\'t been sleeping well lately.', 'Sleep issues can be really frustrating. What\'s keeping you awake?', 'My mind won\'t stop racing.', 'That sounds exhausting. Have you tried any relaxation techniques?']
        },
        {
            'conv_id': '8',
            'situation': 'I feel like a failure',
            'emotion': 'sadness',
            'utterance': ['I feel like I\'m failing at everything.', 'Those feelings can be really heavy. You\'re not alone in feeling this way.', 'Nothing I do turns out right.', 'It\'s brave of you to acknowledge these feelings. What would success look like to you?']
        },
        {
            'conv_id': '9',
            'situation': 'I\'m worried about my health',
            'emotion': 'fear',
            'utterance': ['I\'m really worried about my health.', 'Health concerns can be frightening. What specifically worries you?', 'What if something is seriously wrong?', 'It\'s understandable to have these fears. Have you talked to a doctor about your concerns?']
        },
        {
            'conv_id': '10',
            'situation': 'I feel lonely',
            'emotion': 'sadness',
            'utterance': ['I feel so lonely all the time.', 'Loneliness can be really painful. You\'re not alone in feeling this way.', 'No one understands me.', 'I hear how much that hurts. What kinds of connections are you looking for?']
        }
    ]

    # Generate more conversations by varying the base ones
    conversations = []
    for i in range(num_samples):
        base_conv = base_conversations[i % len(base_conversations)]
        conv_id = f"{base_conv['conv_id']}_{i//len(base_conversations) + 1}"

        conversations.append({
            'conv_id': conv_id,
            'situation': base_conv['situation'],
            'emotion': base_conv['emotion'],
            'utterance': base_conv['utterance']
        })

    # Convert to dataset format
    train_data = {
        'conv_id': [conv['conv_id'] for conv in conversations[:num_samples//2]],
        'situation': [conv['situation'] for conv in conversations[:num_samples//2]],
        'emotion': [conv['emotion'] for conv in conversations[:num_samples//2]],
        'utterance': [conv['utterance'] for conv in conversations[:num_samples//2]]
    }

    val_data = {
        'conv_id': [conv['conv_id'] for conv in conversations[num_samples//2:]],
        'situation': [conv['situation'] for conv in conversations[num_samples//2:]],
        'emotion': [conv['emotion'] for conv in conversations[num_samples//2:]],
        'utterance': [conv['utterance'] for conv in conversations[num_samples//2:]]
    }

    print(f"Synthetic train samples: {len(train_data['conv_id'])}")
    print(f"Synthetic validation samples: {len(val_data['conv_id'])}")

    return train_data, val_data

def preprocess_function(examples, tokenizer, max_length=512):
    """Preprocess the dataset for training."""
    conversations = []
    batch_size = len(next(iter(examples.values())))

    for i in range(batch_size):
        if 'dialog' in examples:
            dialog = examples['dialog'][i]
            conv_text = ""
            for j, turn in enumerate(dialog):
                speaker = "Speaker: " if j % 2 == 0 else "Listener: "
                conv_text += f"{speaker}{turn}\n"
            conversations.append(conv_text.strip())
            continue

        if 'utterance' in examples and 'conv_id' in examples:
            context = f"Context: {examples['situation'][i]} Emotion: {examples['emotion'][i]}\n"
            utterances = examples['utterance'][i]
            conv_text = context
            for j, utterance in enumerate(utterances):
                if j % 2 == 0:
                    conv_text += f"Speaker: {utterance}\n"
                else:
                    conv_text += f"Listener: {utterance}\n"
            conversations.append(conv_text.strip())
            continue

        if 'previous_utterance' in examples:
            conv_text = ""
            if examples.get('context'):
                conv_text += f"Context: {examples['context'][i]}\n"

            prev_utterances = examples['previous_utterance'][i]
            if isinstance(prev_utterances, list):
                for j, utterance in enumerate(prev_utterances):
                    speaker = "User: " if j % 2 == 0 else "Assistant: "
                    conv_text += f"{speaker}{utterance}\n"

            responses = examples.get('guided_messages', examples.get('free_messages', []))[i]
            if isinstance(responses, list):
                for response in responses:
                    conv_text += f"Assistant: {response}\n"

            conversations.append(conv_text.strip())
            continue

        conv_text = ""
        for key, values in examples.items():
            if key == 'label_candidates':
                continue
            value = values[i]
            if isinstance(value, list):
                for item in value:
                    conv_text += f"{key}: {item}\n"
            else:
                conv_text += f"{key}: {value}\n"
        conversations.append(conv_text.strip())

    tokenized = tokenizer(
        conversations,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors="pt"
    )

    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized

def create_dataset(train_data, val_data, tokenizer):
    """Create tokenized datasets."""
    print("Preprocessing data...")

    # Create datasets from the data
    if hasattr(train_data, 'column_names'):  # Dataset object
        train_dataset = train_data
        val_dataset = val_data
    else:  # Dictionary format
        train_dataset = Dataset.from_dict(train_data)
        val_dataset = Dataset.from_dict(val_data)

    # Tokenize
    tokenized_train = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )

    tokenized_val = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names
    )

    return tokenized_train, tokenized_val

def fine_tune_model(model_name="distilgpt2", output_dir="./mental_health_chatbot", num_train_epochs=3, max_train_samples=None):
    """Fine-tune the model."""
    print(f"Loading {model_name} model and tokenizer...")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Add padding token if it doesn't exist
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and preprocess data
    train_data, val_data = load_and_preprocess_data(max_train_samples)
    train_dataset, val_dataset = create_dataset(train_data, val_data, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy="steps",  # Updated parameter name
        eval_steps=500,
        save_steps=1000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    # Save the fine-tuned model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Model saved to {output_dir}")
    return model, tokenizer

def main():
    parser = argparse.ArgumentParser(description="Fine-tune a model for mental health chatbot")
    parser.add_argument("--model", default="distilgpt2", help="Base model to fine-tune")
    parser.add_argument("--output_dir", default="./mental_health_chatbot", help="Output directory")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Maximum number of training samples to use")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Fine-tune the model
    model, tokenizer = fine_tune_model(args.model, args.output_dir, args.num_train_epochs, args.max_train_samples)

    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    main()