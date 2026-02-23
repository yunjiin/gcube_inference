from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, pipeline
from huggingface_hub import login
import torch
from .config import settings

class ModelBundle:
    def __init__(self):
        self.pipe = None
        self.loaded = False

    def load(self):
        if settings.hf_token:
            login(token=settings.hf_token)

        if not settings.model_id:
            raise ValueError("MODEL_ID environment variable is required.")

        # device 설정
        if settings.device == "cpu":
            device = -1
        elif settings.device == "cuda":
            device = 0
        else:
            # auto
            device = 0 if torch.cuda.is_available() else -1

        common_kwargs = {
            "revision": settings.revision,
            "trust_remote_code": True,  # 필요 없으면 False로
        }
        # None 값 제거
        common_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}

        # task별 pipeline 구성
        if settings.task == "text-generation":
            tok = AutoTokenizer.from_pretrained(settings.model_id, **common_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                settings.model_id,
                torch_dtype=torch.float16 if device != -1 else None,
                low_cpu_mem_usage=True,
                **common_kwargs
            )
            self.pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tok,
                device=device
            )

        elif settings.task == "text-classification":
            tok = AutoTokenizer.from_pretrained(settings.model_id, **common_kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(
                settings.model_id,
                torch_dtype=torch.float16 if device != -1 else None,
                low_cpu_mem_usage=True,
                **common_kwargs
            )
            self.pipe = pipeline(
                "text-classification",
                model=model,
                tokenizer=tok,
                device=device
            )

        else:
            raise ValueError(f"Unsupported TASK: {settings.task}")

        self.loaded = True

model_bundle = ModelBundle()