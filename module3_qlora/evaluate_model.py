# Module 3 — Model Evaluation after QLoRA Fine-tuning
import sys
sys.path.append("..")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import BASE_MODEL, OUTPUT_DIR, HF_REPO

TEST_PROMPTS = [
    "[INST] What is Retrieval-Augmented Generation (RAG)? [/INST]",
    "[INST] Explain the difference between LangChain and LangGraph. [/INST]",
    "[INST] What are AI agents and how do they work? [/INST]",
    "[INST] How does QLoRA reduce memory usage during fine-tuning? [/INST]",
    "[INST] What is the role of vector databases in RAG systems? [/INST]"
]

def load_finetuned_model():
    """Charge le modèle fine-tuné depuis le dossier local."""
    print(f"Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print(f"Loading LoRA adapter from: {OUTPUT_DIR}")
    model = PeftModel.from_pretrained(model, OUTPUT_DIR)
    model = model.merge_and_unload()
    print("Model loaded and LoRA merged!")
    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_new_tokens=256):
    """Génère une réponse du modèle fine-tuné."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("[/INST]")[-1].strip()


def evaluate(model, tokenizer):
    """Évalue le modèle sur les prompts de test."""
    print("\n=== AgentForge Model Evaluation ===\n")
    results = []
    for i, prompt in enumerate(TEST_PROMPTS):
        print(f"--- Test {i+1} ---")
        print(f"Q: {prompt.replace('[INST]', '').replace('[/INST]', '').strip()}")
        response = generate_response(model, tokenizer, prompt)
        print(f"A: {response[:300]}...")
        print()
        results.append({
            "prompt": prompt,
            "response": response
        })
    return results


if __name__ == "__main__":
    model, tokenizer = load_finetuned_model()
    results = evaluate(model, tokenizer)
    print(f"Evaluation complete — {len(results)} prompts tested")