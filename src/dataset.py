from datasets import load_from_disk
from torch.utils.data import DataLoader
import config


def get_dataset(train: bool = True):
    path = str(config.DATA_PROCESSED_DIR / ('train' if train else 'test'))
    dataset = load_from_disk(path)

    dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'cat'])

    return dataset


def get_dataloader(train: bool = True):
    return DataLoader(
        get_dataset(train),
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        shuffle=train
    )


if __name__ == "__main__":
    dataloader = get_dataloader(train=True)
    for batch in dataloader:
        print({k: v.shape for k, v in batch.items()})
        break
