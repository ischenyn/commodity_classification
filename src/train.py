import time
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler
from tqdm import tqdm

import config
from model import ReviewAnalyzeModel
from dataset import get_dataloader
from evaluate import evaluate_model


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, scaler):
    """
    训练一个 epoch：把整个训练集过一遍
    返回这个 epoch 的平均 loss
    """
    model.train()
    total_loss = 0

    # ② 遍历每个 batch
    # tqdm 是进度条，desc 是进度条左边的说明文字
    for batch in tqdm(dataloader, desc='训练'):
        # ③ 把数据移到指定设备（CPU 或 GPU）
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        # label 要转成 float，因为 BCEWithLogitsLoss 要求输入是浮点数
        labels = batch['cat'].long().to(device)

        # ④ 清除上一个 batch 的梯度
        # PyTorch 默认梯度会累加，每个 batch 开始前必须清零
        optimizer.zero_grad()

        with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
            # ⑤ 前向传播：把数据喂给模型，得到预测结果
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # outputs shape: (batch_size,)，每个样本一个 logit

            # ⑥ 计算损失
            # BCEWithLogitsLoss 内部自动做 sigmoid，不需要手动做
            loss = loss_fn(outputs, labels)

        # ⑦ 反向传播：计算每个参数对 loss 的梯度
        # loss.backward()
        scaler.scale(loss).backward()

        # ⑧ 更新参数：用梯度更新模型权重
        # optimizer.step()
        scaler.step(optimizer)
        scaler.update()

        # ⑨ 累加 loss，用于计算平均值
        # loss.item() 把 tensor 转成 Python 数字
        total_loss += loss.item()

    # 返回这个 epoch 的平均 loss
    return total_loss / len(dataloader)


def evaluate_loss(model, dataloader, loss_fn, device):
    """
    在验证集上计算 loss，不更新参数
    :param model:
    :param dataloader:
    :param loss_fn:
    :param device:
    :return:
    """
    model.eval()
    total_loss = 0

    with torch.no_grad():  # 关闭梯度计算，节省显存
        for batch in tqdm(dataloader, desc='验证'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['cat'].long().to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item()
    return total_loss / len(dataloader)


def train():
    """
    训练主函数：初始化所有组件，执行多轮训练
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    train_loader = get_dataloader(train=True)
    val_loader = get_dataloader(train=False)
    print("数据集加载完成")

    model = ReviewAnalyzeModel(freeze_bert=False).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)


    weights = torch.tensor([1.0 / c for c in config.CLASS_COUNTS])
    weights = weights / weights.sum()
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=config.PATIENCE // 2
    )

    device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
    scaler = GradScaler(device=device_type)

    writer = SummaryWriter(log_dir=str(config.LOGS_DIR / time.strftime("%Y%m%d-%H%M%S")))

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, config.EPOCHS + 1):
        print(f"========== Epoch {epoch} ==========")
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)

        scheduler.step(val_loss)

        print(f"train loss: {train_loss:.4f}  val loss: {val_loss:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.flush()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), config.MODEL_DIR / 'model.pt')
            print(f"模型已保存，当前最优loss: {best_val_loss:.4f}")
        else:
            no_improve += 1
            print(f"验证集未改善，已连续 {no_improve} 轮")

            if no_improve >= config.PATIENCE:
                print(f"触发 Early Stopping，停止训练")
                break

    writer.close()

    print("========== 开始评估 ==========")
    model.load_state_dict(torch.load(config.MODEL_DIR / 'model.pt', map_location=device, weights_only=True))
    test_loader = get_dataloader(train=False)
    evaluate_model(model, test_loader, device)


if __name__ == '__main__':
    train()
