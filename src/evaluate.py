from tqdm import tqdm
from sklearn.metrics import classification_report
import config
from predict import predict_batch


def evaluate_model(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc='评估'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].tolist()

        probs = predict_batch(input_ids, attention_mask, model)
        preds = [1 if p >= config.THRESHOLD else 0 for p in probs]

        all_preds.extend(preds)
        all_labels.extend(labels)

    print(classification_report(
        all_labels,
        all_preds,
        target_names=['负面', '正面']
    ))

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    return acc
