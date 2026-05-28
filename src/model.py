from transformers import AutoModel, AutoTokenizer
import torch
import torch.nn as nn
import config


class ReviewAnalyzeModel(nn.Module):
    def __init__(self, freeze_bert=True):
        super().__init__()

        self.model = AutoModel.from_pretrained(config.PRETRAINED_MODEL_NAME)
        self.dropout = nn.Dropout(config.DROPOUT)

        num_labels = 1 if config.NUM_CLASSES == 2 else config.NUM_CLASSES
        self.classifier = nn.Linear(self.model.config.hidden_size, num_labels)

        if freeze_bert:
            self.model.requires_grad_(False)

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids, attention_mask)

        cls_outputs = outputs.last_hidden_state[:, 0, :]

        cls_outputs = self.dropout(cls_outputs)

        logits = self.classifier(cls_outputs)

        if config.NUM_CLASSES == 2:
            return logits.squeeze(-1)
        return logits


def load_model(device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL_NAME)

    model = ReviewAnalyzeModel().to(device)
    model.load_state_dict(torch.load(config.MODEL_DIR / 'model.pt', map_location=device, weights_only=True))

    model.eval()

    return model, tokenizer, device
