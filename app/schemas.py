from pydantic import BaseModel, Field
from typing import Any, Optional

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_id: str

class InferRequest(BaseModel):
    text: str = Field(..., min_length=1)
    # 생성 모델용 옵션 (필요 시 요청에서 override 가능)
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = None

class InferResponse(BaseModel):
    model_id: str
    task: str
    output: Any