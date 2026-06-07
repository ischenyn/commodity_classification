import torch
import config
from model import load_model


def predict_batch(input_ids, attention_mask, model):
    model.eval()
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        return torch.softmax(logits, dim=1).tolist()


def predict_text(text, model, tokenizer, device):
    encoded = tokenizer(
        text,
        max_length=config.SEQ_LEN,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)

    probs = predict_batch(input_ids, attention_mask, model)[0]
    pred_idx = probs.index(max(probs))

    return config.CLASS_NAMES[pred_idx], max(probs)


def run_predict():
    model, tokenizer, device = load_model()

    print('请输入评价（输入q 或者 quit 退出）：')
    while True:
        text = input('> ').strip()
        if text.lower() in {'q', 'quit'}:
            break

        if not text:
            print('输入不能为空，请重新输入')
            continue

        try:
            class_name, prob = predict_text(text, model, tokenizer, device)
            print(f"分类标签为：{class_name}，置信度为：{prob:.2f}")
        except Exception as e:
            print(f"预测失败：{e}，请重试")


if __name__ == '__main__':
    run_predict()
