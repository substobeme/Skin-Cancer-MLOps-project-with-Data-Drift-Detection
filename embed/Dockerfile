FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir torch torchvision pillow numpy

COPY embed.py .

CMD ["python", "embed.py"]

