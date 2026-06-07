from datasets import load_dataset, ClassLabel
from transformers import AutoTokenizer
import config


def process_data():
    """
    数据预处理主流程：
    1. 加载原始数据
    2. 数据清洗
    3. 划分训练/测试集
    4. Tokenize
    5. 保存
    """
    # 1. 加载原始 CSV 数据
    dataset = load_dataset('csv', data_files=str(config.DATA_RAW_DIR / 'online_shopping_10_cats.csv'))['train']

    # 2. 数据清洗
    dataset = dataset.filter(lambda x: x['review'] is not None and x['review'].strip() != '')

    # 3. 转换标签类型：字符串 → 整数索引 → ClassLabel
    label_to_id = {name: i for i, name in enumerate(config.CLASS_NAMES)}
    dataset = dataset.map(lambda x: {'cat': label_to_id[x['cat']]})
    dataset = dataset.cast_column('cat', ClassLabel(names=config.CLASS_NAMES))

    # 4. 划分数据集
    dataset_dict = dataset.train_test_split(test_size=config.TEST_SIZE, seed=config.RANDOM_SEED, stratify_by_column='cat')

    # 5. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL_NAME)

    # 6. 定义 tokenize 函数
    def tokenize(example):
        return tokenizer(
            example['review'],
            max_length=config.SEQ_LEN,
            truncation=True,
            padding='max_length'
        )

    # 7. 执行 Map 操作
    dataset_dict = dataset_dict.map(tokenize, batched=True, remove_columns=['review', 'label'],
                                    num_proc=config.NUM_WORKERS)

    # 8. 保存到磁盘
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dict['train'].save_to_disk(config.DATA_PROCESSED_DIR / 'train')
    dataset_dict['test'].save_to_disk(config.DATA_PROCESSED_DIR / 'test')


if __name__ == '__main__':
    process_data()
