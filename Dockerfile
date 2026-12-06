FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# المكتبات الأول، قبل الكود، عشان Docker يحتفظ بالطبقة دي لو الكود بس اتغيّر.
# --extra-index-url عشان torch ينزل نسخة الـ CPU الخفيفة (نسخة الـ GPU حجمها بالجيجات).
COPY requirements.txt .
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# بننزّل موديل الـ Embeddings جوه الـ image، فالتشغيل بعد كده مش محتاج إنترنت
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY ui ./ui

EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]