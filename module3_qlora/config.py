# Module 3 — QLoRA Fine-tuning Configuration (T4 GPU - Memory Optimized)

# Model
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
NEW_MODEL = "agentforge-mistral-7b-qlora"

# QLoRA parameters
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]

# Training parameters
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 2e-4
MAX_LENGTH = 256
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01

# Dataset
DATASET_NAME = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"
MAX_SAMPLES = 500

# Output
OUTPUT_DIR = "agentforge-mistral-qlora"
HF_REPO = "Walid692/agentforge-mistral-7b-qlora"