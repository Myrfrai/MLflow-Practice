FROM python:3.11-slim

WORKDIR /app

COPY /data /data

COPY /src /src

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

CMD ["python", "/src/train.py"]
