import os
from pydantic import BaseModel

class Settings(BaseModel):
    model_id: str = os.getenv("MODEL_ID", "")
    revision: str | None = os.getenv("MODEL_REVISION")  # commit sha or tag (optional)
    hf_token: str | None = os.getenv("HF_TOKEN")        # for private repo (optional)
    task: str = os.getenv("TASK", "text-generation")    # or "text-classification"
    device: str = os.getenv("DEVICE", "auto")           # "auto" | "cuda" | "cpu"
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "128"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.7"))

settings = Settings()