FROM python:3.11.12-slim

# System deps
RUN apt-get update && \
    apt-get install -y libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev curl bzip2 libmagic1 file gcc    build-essential python3-dev libglib2.0-0 libleptonica-dev tesseract-ocr libtesseract-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV PATH="/usr/bin/tesseract:$PATH"

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

RUN uv pip install --system --upgrade pip && \
    uv pip install --system \
      python-doctr[torch] \
      torch \
      torchvision \
      requests \
      pillow \
      numpy \
      python-dotenv \
      openai \
      anthropic \
      mistralai \
      google-genai \
      python-magic \
      python-docx \
      pymupdf \
      pypdf2 \
      lxml \
      pycocotools \
      azureml-inference-server-http \
      azure-identity \
      azureml-core \
      azureml-mlflow \
      azureml-metrics[all] \
      azureml-evaluate-mlflow \
      fastapi[all] \
      uvicorn \
      pytesseract \ 
      onnxtr[cpu-headless]

RUN uv pip install --system onnxruntime==1.19.0
      
# Copy project files
COPY . /app
      
# Create app folder
WORKDIR /app

# Expose port
EXPOSE 8000

# Start FastAPI app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "3"]