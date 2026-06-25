# Module 3 — QLoRA Fine-tuning with PEFT
import sys
sys.path.append("..")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from transformers import BitsAndBytesConfig
import mlflow
import mlflow.pytorch
from config import (
    BASE_MODEL, NEW_MODEL,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES,
    NUM_EPOCHS, BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE, MAX_LENGTH, WARMUP_RATIO, WEIGHT_DECAY,
    OUTPUT_DIR
)
from prepare_dataset import load_and_prepare


def load_model_and_tokenizer():
    """Charge le modèle en 4-bit quantization."""
    print(f"Loading model: {BASE_MODEL}")

    # Configuration 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    # Chargement modèle quantifié
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        #device_map="auto",
        device_map={"": 0},
        trust_remote_code=True
    )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Model loaded — params: {model.num_parameters():,}")
    return model, tokenizer


def apply_qlora(model):
    """Applique QLoRA sur le modèle."""
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, lora_config)

    # Afficher les paramètres entraînables
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    return model


def train(model, tokenizer, dataset):
    """Lance l'entraînement avec MLflow tracking."""

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=50,
        report_to="none"
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=data_collator
    )

    # MLflow tracking
    mlflow.set_experiment("agentforge_qlora")
    with mlflow.start_run():
        mlflow.log_params({
            "base_model": BASE_MODEL,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_samples": 5000
        })

        print("Starting training...")
        trainer.train()

        # Log métriques finales
        metrics = trainer.evaluate()
        mlflow.log_metrics({
            "eval_loss": metrics["eval_loss"],
        })
        print(f"Eval loss: {metrics['eval_loss']:.4f}")

    return trainer


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    model = apply_qlora(model)
    dataset = load_and_prepare(tokenizer)
    trainer = train(model, tokenizer, dataset)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")