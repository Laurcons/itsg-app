FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    py-cord \
    python-dotenv \
    mediapipe \
    transformers \
    torch \
    torchvision

COPY . .

RUN python get_landmarker.py && \
    python get_text_model.py

CMD ["python", "bot.py"]
