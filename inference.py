"""
Inference helper using roberta-base-openai-detector from HuggingFace.

No training required — weights download automatically on first run (~500 MB).
The model was trained by OpenAI to detect fake/machine-generated text.

Label mapping:
    "LABEL_0" → Real (human-written)
    "LABEL_1" → Fake (machine-generated / suspicious)
"""

from transformers import pipeline

_classifier = None


def _load_model():
    global _classifier
    print("[model] Loading roberta-base-openai-detector from HuggingFace ...")
    _classifier = pipeline(
        "text-classification",
        model="roberta-base-openai-detector",
        truncation=True,
        max_length=512,
    )
    print("[model] Ready.")


def predict(text: str) -> dict:
    """
    Returns:
        {
            "label":      "Fake" | "Real",
            "confidence": float  [0, 1]
        }
    """
    global _classifier

    if _classifier is None:
        _load_model()

    result = _classifier(text)[0]

    # LABEL_1 = Fake, LABEL_0 = Real
    is_fake    = result["label"] == "LABEL_1"
    label      = "Fake" if is_fake else "Real"
    confidence = round(result["score"], 4)

    return {"label": label, "confidence": confidence}

