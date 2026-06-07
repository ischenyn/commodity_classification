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

# ========== 分类任务 ==========
NUM_CLASSES = 10
CLASS_NAMES = ['书籍', '平板', '手机', '水果', '洗发水', '热水器', '蒙牛', '衣服', '计算机', '酒店']
CLASS_COUNTS = [3851, 10000, 2323, 10000, 10000, 575, 2033, 10000, 3992, 10000]

# ========== 训练超参数配置 ==========
LEARNING_RATE = 1e-5
EPOCHS = 30
PATIENCE = 5
DROPOUT = 0.1
WEIGHT_DECAY = 0.01
