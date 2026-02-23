from fastapi import FastAPI, HTTPException
from .config import settings
from .model_loader import model_bundle
from .schemas import HealthResponse, InferRequest, InferResponse
from .inference import run_infer

app = FastAPI(title="HF Inference Server", version="1.0.0")

@app.on_event("startup")
def startup_event():
    # 컨테이너 시작 시 모델 다운로드+로드
    try:
        model_bundle.load()
    except Exception as e:
        # 로딩 실패 시 로그만 남기고 서버는 뜰 수 있는데,
        # health에서 model_loaded=false로 확인 가능하게
        print(f"[Startup] Model load failed: {e}")

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=model_bundle.loaded,
        model_id=settings.model_id
    )

@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest):
    if not model_bundle.loaded:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        output = run_infer(req.text, req.max_new_tokens, req.temperature)
        return InferResponse(model_id=settings.model_id, task=settings.task, output=output)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))