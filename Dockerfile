FROM python:3.13-slim

WORKDIR /app

COPY requirements-app.txt .

RUN pip install --no-cache-dir \
    torch==2.16.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ ./src/
COPY app/ ./app/
COPY checkpoints/ ./checkpoints/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]