"""설정"""

# 경로 - 로컬 base_model 사용
MODEL_ID = "./base_model" 
OUTPUT_DIR = "./model"

# 나머지 그대로
DATASET_ID = "LGAI-EXAONE/MANTA-1M"
NUM_SAMPLES = 512
MAX_LENGTH = 1024

SCHEME = "W4A16"
TARGETS = ["Linear"]
IGNORE = ["embed_tokens", "lm_head"]
GROUP_SIZE = 128
