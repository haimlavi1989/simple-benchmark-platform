# AI Model Benchmarking Platform Dockerfile
# Optimized for ML workloads with GPU support

FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    TORCH_HOME=/app/torch_cache \
    HF_HOME=/app/hf_cache

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    wget \
    htop \
    vim \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create cache directories
RUN mkdir -p /app/torch_cache /app/hf_cache /app/data

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY tests/ ./tests/

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash redhat && \
    chown -R redhat:redhat /app
USER redhat

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]