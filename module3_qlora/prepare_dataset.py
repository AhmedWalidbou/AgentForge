# Module 3 — Dataset Preparation for QLoRA Fine-tuning

import sys
sys.path.append("..")

from datasets import load_dataset
from config import DATASET_NAME, DATASET_SPLIT, MAX_SAMPLES, MAX_LENGTH
from transformers import AutoTokenizer
from config import BASE_MODEL


def load_and_prepare(tokenizer):
    """Charge et prépare le dataset pour le fine-tuning."""
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)

    # Prendre un subset
    dataset = dataset.select(range(MAX_SAMPLES))
    print(f"Dataset size: {len(dataset)} samples")

    def format_conversation(example):
        """Formate les conversations en prompt Mistral."""
        messages = example["messages"]
        text = ""
        for msg in messages:
            if msg["role"] == "user":
                text += f"[INST] {msg['content']} [/INST]"
            elif msg["role"] == "assistant":
                text += f" {msg['content']} </s>"
        return {"text": text}

    def tokenize(example):
        """Tokenise les exemples."""
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length"
        )
        result["labels"] = result["input_ids"].copy()
        return result

    print("Formatting conversations...")
    dataset = dataset.map(format_conversation)

    print("Tokenizing...")
    dataset = dataset.map(tokenize, batched=True)

    # Split train/eval 90/10
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    print(f"Train: {len(dataset['train'])} | Eval: {len(dataset['test'])}")

    return dataset


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    dataset = load_and_prepare(tokenizer)
    print("Dataset ready!")
    print(dataset["train"][0]["text"][:200])  
