import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "michelleli99/emotion_text_classifier"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

_id2label = model.config.id2label

EMOJI_MAP = {
    "joy": "\U0001f604",       # 😄
    "anger": "\U0001f620",     # 😠
    "fear": "\U0001f628",      # 😨
    "disgust": "\U0001f922",   # 🤢
    "neutral": "\U0001f610",   # 😐
    "surprise": "\U0001f62e",  # 😮
    "sadness": "\U0001f622",   # 😢
}


def classify(text: str) -> tuple[str, float]:
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)
    score, idx = probs.max(dim=-1)
    return _id2label[idx.item()], score.item()


def classify_all(text: str) -> dict[str, float]:
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    return {_id2label[i]: probs[i].item() for i in range(len(_id2label))}
