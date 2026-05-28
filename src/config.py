from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

DATA_RAW_DIR = BASE_DIR / 'data' / 'raw'
DATA_PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
LOGS_DIR = BASE_DIR / 'logs'
MODEL_DIR = BASE_DIR / 'model'

# ========== 预训练模型配置 ==========
PRETRAINED_MODEL_NAME = 'bert-base-chinese'

# ========== 数据参数配置 ==========
SEQ_LEN = 128
BATCH_SIZE = 64
TEST_SIZE = 0.2
RANDOM_SEED = 42
NUM_WORKERS = 4
PIN_MEMORY = True

# ========== 训练超参数配置 ==========
LEARNING_RATE = 1e-5
EPOCHS = 30
NUM_CLASSES = 2
PATIENCE = 5
DROPOUT = 0.1

# ========== 推理参数配置 ==========
THRESHOLD = 0.5
