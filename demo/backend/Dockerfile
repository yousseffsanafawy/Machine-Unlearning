FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RESULTS_ROOT=/app/results
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
ARG LIVE_CPU=0
RUN if [ "$LIVE_CPU" = "1" ]; then \
      python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2; \
    fi
ENV LIVE_CPU=${LIVE_CPU}
COPY main.py inference.py ./
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=3)"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
