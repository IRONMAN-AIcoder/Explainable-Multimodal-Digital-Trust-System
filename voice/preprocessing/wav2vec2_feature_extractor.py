"""
wav2vec2_feature_extractor.py

Frozen Wav2Vec2-base feature extraction for the Voice Module's
supplementary generalization-focused model.

Uses PyTorch, not TensorFlow: Hugging Face's `transformers` library
removed all TensorFlow/Flax model classes in v5.0 (released Jan 2026),
so `TFWav2Vec2Model` no longer exists. This is a deliberate, scoped
exception to EMDTS's TensorFlow-primary decision — PyTorch is used ONLY
here, for the frozen pretrained backbone; the classifier head trained on
top of these embeddings (voice/models/wav2vec2_classifier.py) is plain
Keras, same as the rest of the project.

The backbone is NEVER fine-tuned — weights stay frozen throughout. Every
function here only ever does forward-pass feature extraction.
"""

import os
import sys

import numpy as np
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    SAMPLE_RATE,
    WAV2VEC2_MODEL_NAME,
)

_model = None
_device = None


def _cuda_actually_usable() -> bool:
    """
    torch.cuda.is_available() only checks that a CUDA device is present —
    it returns True even when the installed PyTorch build has no
    compiled kernels for that specific GPU architecture (observed on
    Kaggle's P100: compute capability 6.0, unsupported by recent PyTorch
    builds that only ship kernels for 7.0+). Actually try a tiny op and
    fall back to CPU if it fails, rather than crashing partway through
    every single window's feature extraction.
    """
    if not torch.cuda.is_available():
        return False
    try:
        _ = (torch.zeros(1, device="cuda") + 1).cpu()
        return True
    except Exception:
        return False


def _get_model():
    """
    Lazily load the frozen Wav2Vec2-base model (downloaded once from
    Hugging Face on first use — or loaded from a local directory if
    WAV2VEC2_MODEL_NAME is set to a local path — then cached locally by
    `transformers` itself). Loaded once per process and reused — this is
    the expensive step, not something to repeat per file.
    """
    global _model, _device
    if _model is None:
        from transformers import Wav2Vec2Model

        _device = torch.device("cuda" if _cuda_actually_usable() else "cpu")
        if _device.type == "cpu" and torch.cuda.is_available():
            print("WARNING: A CUDA GPU is present but not usable with this "
                  "PyTorch build (likely an unsupported GPU architecture, "
                  "e.g. Kaggle's P100). Falling back to CPU for Wav2Vec2 "
                  "feature extraction — slower, but frozen inference only, "
                  "so still workable.")
        _model = Wav2Vec2Model.from_pretrained(WAV2VEC2_MODEL_NAME)
        _model.eval()
        _model.to(_device)
        for param in _model.parameters():
            param.requires_grad = False  # frozen — never fine-tuned
    return _model, _device


def extract_embedding_from_window(audio_window: np.ndarray) -> np.ndarray:
    """
    Run one audio window through the frozen Wav2Vec2-base backbone and
    return a fixed-size pooled embedding.

    Pooling: mean AND standard deviation across time, concatenated
    (a standard, simple approach for turning a variable-length sequence
    of frame embeddings into one fixed-size utterance-level vector —
    capturing both "typical" content and how much it varies, similar in
    spirit to — but much simpler than — the attentive statistics pooling
    used in the paper that motivated this addition).

    Args:
        audio_window: 1D float32 audio array at SAMPLE_RATE. Any length
            is fine (Wav2Vec2 handles variable-length input natively,
            unlike the original Conv1D model's fixed 4-second window).

    Returns:
        A 1D numpy array of length 2 * hidden_size (768*2 = 1536 for
        wav2vec2-base): [mean_0..mean_767, std_0..std_767].
    """
    model, device = _get_model()

    # Wav2Vec2 expects roughly zero-mean, unit-variance normalized raw
    # waveform input (standard practice for this model family).
    audio_window = audio_window.astype(np.float32)
    normalized = (audio_window - audio_window.mean()) / (audio_window.std() + 1e-7)

    input_tensor = torch.tensor(normalized, device=device).unsqueeze(0)  # (1, T)
    with torch.no_grad():
        output = model(input_tensor)
    hidden_states = output.last_hidden_state.squeeze(0)  # (frames, 768)

    mean_pooled = hidden_states.mean(dim=0)
    std_pooled = hidden_states.std(dim=0)
    pooled = torch.cat([mean_pooled, std_pooled], dim=0)  # (1536,)

    return pooled.cpu().numpy()


if __name__ == "__main__":
    # Smoke test with synthetic audio. NOTE: this requires downloading
    # facebook/wav2vec2-base from Hugging Face on first run — will only
    # work with internet access to huggingface.co (e.g. on Kaggle/Colab,
    # not in a network-restricted sandbox).
    synthetic_audio = 0.1 * np.sin(
        2 * np.pi * 440 * np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE
    ).astype(np.float32)
    embedding = extract_embedding_from_window(synthetic_audio)
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding stats: mean={embedding.mean():.4f} std={embedding.std():.4f}")
