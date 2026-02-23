from .config import settings
from .model_loader import model_bundle

def run_infer(text: str, max_new_tokens: int | None, temperature: float | None):
    if not model_bundle.loaded or model_bundle.pipe is None:
        raise RuntimeError("Model is not loaded yet.")

    if settings.task == "text-generation":
        mnt = max_new_tokens if max_new_tokens is not None else settings.max_new_tokens
        temp = temperature if temperature is not None else settings.temperature
        out = model_bundle.pipe(
            text,
            max_new_tokens=mnt,
            do_sample=True if temp > 0 else False,
            temperature=temp
        )
        # pipeline output 형태: [{"generated_text": "..."}]
        return out

    if settings.task == "text-classification":
        return model_bundle.pipe(text)

    raise ValueError("Unsupported task")