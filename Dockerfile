FROM python:3.12-slim

WORKDIR /app

# Install minimal system dependencies for OpenCV & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY edge_vision/ ./edge_vision/

EXPOSE 8000 8501
