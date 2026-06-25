# Module 3 — QLoRA Fine-tuning Configuration 

# Model
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
NEW_MODEL = "agentforge-mistral-7b-qlora"

# QLoRA parameters — A100 optimized
LORA_R = 128
LORA_ALPHA = 256
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj",
    "v_proj", 
    "k_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

# Training parameters — A100 optimized
NUM_EPOCHS = 5
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
MAX_LENGTH = 512
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01

# Dataset
DATASET_NAME = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"
MAX_SAMPLES = 5000

# Output
OUTPUT_DIR = "agentforge-mistral-qlora"
HF_REPO = "Walid692/agentforge-mistral-7b-qlora" 
