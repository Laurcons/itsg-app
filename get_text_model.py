#!/usr/bin/python3
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "michelleli99/emotion_text_classifier"

AutoTokenizer.from_pretrained(MODEL_NAME)
AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
