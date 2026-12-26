FROM python:3.12-slim

WORKDIR /app

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG INSTALL_IMAGE_DEPS=false

# Install PyTorch in its own cached layer (CPU-only by default to avoid ~3-4 GB CUDA wheels)
RUN pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} torch

COPY requirements.txt requirements-image.txt ./
RUN if [ "$INSTALL_IMAGE_DEPS" = "true" ]; then \
        pip install --no-cache-dir --extra-index-url ${TORCH_INDEX_URL} -r requirements-image.txt; \
    else \
        pip install --no-cache-dir -r requirements.txt; \
    fi

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]
