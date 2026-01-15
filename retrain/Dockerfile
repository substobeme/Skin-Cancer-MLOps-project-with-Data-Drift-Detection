FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir torch torchvision pillow

COPY retrain.py .

CMD ["python", "retrain.py"]
