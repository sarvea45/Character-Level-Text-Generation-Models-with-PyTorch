FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
# Ensure we map to the CPU version for PyTorch to keep image smaller and avoid missing CUDA drivers.
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Code will be mounted directly in docker-compose.yml
CMD ["python", "src/train.py", "--help"]
