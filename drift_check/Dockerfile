FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir numpy scipy

COPY drift.py .

CMD ["python", "drift.py"]

