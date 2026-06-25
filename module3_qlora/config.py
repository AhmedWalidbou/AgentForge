# Module 3 — QLoRA Fine-tuning Configuration (T4 GPU)

# Model
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
NEW_MODEL = "agentforge-mistral-7b-qlora"

# QLoRA parameters — T4 optimized
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]

# Training parameters — T4 optimized
NUM_EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 1e-4
MAX_LENGTH = 512
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01

# Dataset
DATASET_NAME = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"
MAX_SAMPLES = 1000

# Output
OUTPUT_DIR = "agentforge-mistral-qlora"
HF_REPO = "Walid692/agentforge-mistral-7b-qlora"