FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app

# 기본 유틸 (필요 시)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl \
 && rm -rf /var/lib/apt/lists/*

# 파이썬 의존성
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 앱 코드 복사
COPY app ./app

# HF 캐시 경로(선택): 컨테이너 내부 경로를 고정해두면 편함
ENV HF_HOME=/cache/huggingface
ENV TRANSFORMERS_CACHE=/cache/huggingface/transformers

# FastAPI 포트
EXPOSE 8000

# 운영에선 worker=1 권장(모델 중복 로딩 방지)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]