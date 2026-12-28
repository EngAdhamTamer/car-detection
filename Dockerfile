FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0 \
    YOLO_OFFLINE=1 \
    ULTRALYTICS_OFFLINE=1 \
    ULTRALYTICS_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# System libraries required by OpenCV and H.264 MP4 export
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000) for Hugging Face Spaces compatibility
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .

# Install CPU-only PyTorch first to keep the Docker image compact and fast to build
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . /app

RUN mkdir -p /app/data/uploads /app/data/exports /tmp/Ultralytics && \
    chown -R user:user /app/data /tmp/Ultralytics

USER user

EXPOSE 7860

CMD ["python", "app.py"]
