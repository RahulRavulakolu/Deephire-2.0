FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libpq-dev curl \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libgomp1 ffmpeg libgl1 && \
    rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU version first (lighter)
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir "setuptools<81" wheel && \
    pip install --no-cache-dir --no-build-isolation openai-whisper==20231117

COPY . .

EXPOSE 6000

HEALTHCHECK --interval=60s --timeout=30s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:6000/health || exit 1

# Pre-warm Whisper model on startup
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "6000", "--workers", "1"]
