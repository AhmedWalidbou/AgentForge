  
# Module 3 — Push fine-tuned model to HuggingFace Hub

import sys
sys.path.append("..")

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
from huggingface_hub import login
import os
from config import BASE_MODEL, OUTPUT_DIR, HF_REPO, NEW_MODEL

def push_model():
    """Publie le modèle fine-tuné sur HuggingFace Hub."""

    # Authentification HuggingFace
    hf_token = os.environ.get("HF_TOKEN")
    login(token=hf_token)
    print(f"Logged in to HuggingFace")

    # Chargement modèle + adapter
    print(f"Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print(f"Loading LoRA adapter: {OUTPUT_DIR}")
    model = PeftModel.from_pretrained(model, OUTPUT_DIR)

    # Fusion LoRA dans le modèle
    print("Merging LoRA weights...")
    model = model.merge_and_unload()

    # Publication sur HuggingFace
    print(f"Pushing to HuggingFace: {HF_REPO}")
    model.push_to_hub(
        HF_REPO,
        use_auth_token=hf_token,
        commit_message="feat: publish AgentForge QLoRA fine-tuned Mistral 7B"
    )
    tokenizer.push_to_hub(
        HF_REPO,
        use_auth_token=hf_token
    )

    print(f"Model published: huggingface.co/{HF_REPO}")
    print("Done!")

if __name__ == "__main__":
    push_model()