"""
audio_feature_extractor.py

Audio feature extraction for the Voice Module. The single-window
extraction logic (extract_features_from_window) is an EXACT reproduction
of the already-validated prototype's extract_audio_features function —
same MFCC/Chroma/ZCR parameters, same padding/truncation, same output
shape (126, 26). Per spec, this baseline is not being redesigned.

What's new here is split_into_windows: rather than only ever looking at
a clip's first MAX_AUDIO_SAMPLES samples (the prototype's original
behavior), this splits an arbitrary-length clip into independent
fixed-length windows, so a longer clip's full duration can be analyzed
(see voice/inference/voice_conv1d_inference.py) without changing the
model's input shape or retraining anything.

Also new: load_audio() now falls back to ffmpeg for any file librosa's
primary backend (soundfile/libsndfile) doesn't recognize by its actual
content — e.g. .mpeg/.mpg, and, depending on the installed
soundfile/libsndfile version, .m4a/.aac too (libsndfile's own format
coverage varies by version; soundfile>=0.12/librosa>=0.10, this
project's own pinned minimums, don't guarantee every extension in
configs/voice_config.py's SUPPORTED_AUDIO_EXTENSIONS decodes natively).
An upload's extension is a label the person or their browser chose,
not a guarantee of what's actually inside, so the fallback triggers on
a real decode failure, not on the extension. See _decode_via_ffmpeg.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from typing import List

import librosa
import numpy as np
import soundfile as sf

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    HOP_LENGTH,
    MAX_AUDIO_SAMPLES,
    MIN_WINDOW_SECONDS,
    N_CHROMA,
    N_FFT,
    N_MFCC,
    NUMBER_OF_FEATURES,
    SAMPLE_RATE,
    TIME_STEPS,
)


def _decode_via_ffmpeg(file_path: str) -> np.ndarray:
    """
    Fallback for any audio (or audio+video) container librosa's primary
    backend doesn't recognize by content — e.g. an MPEG program-stream
    or MPEG-TS container (.mpeg/.mpg), or, depending on the installed
    libsndfile version, .m4a/.aac. Transcodes to a temporary mono WAV
    at SAMPLE_RATE via ffmpeg, then loads that — WAV always decodes via
    soundfile directly, so this only ever needs to shell out once per
    file, not maintain a second parallel feature-extraction path.

    Raises:
        RuntimeError: if ffmpeg isn't installed, or the file has no
            decodable audio stream at all (e.g. a video file with no
            audio track, or genuinely corrupted data) — ffmpeg's own
            stderr is included so the real reason is visible rather
            than a bare "something went wrong".
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"Cannot decode '{file_path}': its format isn't recognized by this "
            f"project's primary audio backend (soundfile/libsndfile), and ffmpeg "
            f"— the fallback decoder for everything else — isn't installed or "
            f"isn't on PATH. Install ffmpeg (https://ffmpeg.org/download.html) "
            f"to support this file's format."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = os.path.join(tmp_dir, "decoded.wav")
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", file_path,
                "-vn",  # discard any video stream — only the audio matters here
                "-ar", str(SAMPLE_RATE), "-ac", "1",
                wav_path,
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0 or not os.path.exists(wav_path):
            stderr_tail = result.stderr.strip()[-500:] if result.stderr else "(no ffmpeg output captured)"
            raise RuntimeError(
                f"Could not decode '{file_path}' as audio, even via ffmpeg — it may "
                f"have no audio track, or be corrupted. ffmpeg said: {stderr_tail}"
            )
        # WAV is one of soundfile's native formats, so this inner load is
        # the same fast path as any already-supported file — no recursion.
        audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        return audio


def load_audio(file_path: str) -> np.ndarray:
    """
    Load an audio file, resampled to SAMPLE_RATE and downmixed to mono —
    exactly as the prototype does, for any format librosa's primary
    backend (soundfile/libsndfile) reads natively (.wav/.flac/.ogg, and
    modern libsndfile's own .mp3 support). For anything that backend
    doesn't recognize, falls back to ffmpeg (_decode_via_ffmpeg above),
    which covers .m4a/.aac/.mpeg/.mpg and effectively any other audio
    or audio+video container ffmpeg itself understands.

    Raises:
        FileNotFoundError: if the file doesn't exist.
        ValueError: if the decoded audio is empty.
        RuntimeError: if the file's format isn't recognized by either
            backend, or ffmpeg itself isn't installed — see
            _decode_via_ffmpeg's own docstring.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    except sf.LibsndfileError:
        audio = _decode_via_ffmpeg(file_path)

    if len(audio) == 0:
        raise ValueError(f"Decoded audio is empty: {file_path}")
    return audio


def extract_features_from_window(audio_window: np.ndarray) -> np.ndarray:
    """
    Extract the exact 126x26 MFCC+Chroma+ZCR feature matrix the
    prototype model expects, from a single audio window.

    Args:
        audio_window: 1D audio array. Padded with trailing zeros if
            shorter than MAX_AUDIO_SAMPLES, truncated if longer —
            identical to the prototype's behavior.

    Returns:
        A (TIME_STEPS, NUMBER_OF_FEATURES) = (126, 26) numpy array.

    Raises:
        ValueError: if the resulting feature shape doesn't match
            (TIME_STEPS, NUMBER_OF_FEATURES) — should not happen given
            fixed-length input, but guards against silent shape drift.
    """
    if len(audio_window) < MAX_AUDIO_SAMPLES:
        audio_window = np.pad(
            audio_window, (0, MAX_AUDIO_SAMPLES - len(audio_window)), mode="constant"
        )
    else:
        audio_window = audio_window[:MAX_AUDIO_SAMPLES]

    mfcc = librosa.feature.mfcc(
        y=audio_window, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    chroma = librosa.feature.chroma_stft(
        y=audio_window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    zcr = librosa.feature.zero_crossing_rate(
        y=audio_window, frame_length=N_FFT, hop_length=HOP_LENGTH
    )

    min_frames = min(mfcc.shape[1], chroma.shape[1], zcr.shape[1])
    mfcc, chroma, zcr = mfcc[:, :min_frames], chroma[:, :min_frames], zcr[:, :min_frames]

    combined = np.vstack((mfcc, chroma, zcr)).T

    expected_shape = (TIME_STEPS, NUMBER_OF_FEATURES)
    if combined.shape != expected_shape:
        raise ValueError(
            f"Unexpected feature shape. Expected {expected_shape}, got {combined.shape}."
        )
    return combined


def split_into_windows(audio: np.ndarray) -> List[np.ndarray]:
    """
    Split a full-length audio array into non-overlapping
    MAX_AUDIO_SAMPLES-length windows, dropping any trailing fragment
    shorter than MIN_WINDOW_SECONDS (too short to carry meaningful
    signal — e.g. 50ms of leftover audio isn't worth padding to 4s and
    scoring).

    A clip shorter than MAX_AUDIO_SAMPLES entirely still returns exactly
    one window (matching the prototype's original single-window
    behavior for short clips).

    Args:
        audio: Full-length 1D audio array at SAMPLE_RATE.

    Returns:
        A list of 1D audio window arrays (each will be padded/truncated
        to exactly MAX_AUDIO_SAMPLES by extract_features_from_window).
    """
    min_window_samples = int(MIN_WINDOW_SECONDS * SAMPLE_RATE)
    windows = []
    for start in range(0, len(audio), MAX_AUDIO_SAMPLES):
        segment = audio[start : start + MAX_AUDIO_SAMPLES]
        if len(segment) >= min_window_samples:
            windows.append(segment)

    if not windows:
        # Audio shorter than MIN_WINDOW_SECONDS entirely — still analyze it
        # rather than returning nothing.
        windows = [audio]

    return windows


if __name__ == "__main__":
    # Smoke test with synthetic audio (a sine wave), doesn't require any
    # real dataset file.
    synthetic_audio = 0.1 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE * 9) / SAMPLE_RATE)
    windows = split_into_windows(synthetic_audio.astype(np.float32))
    print(f"9s synthetic clip split into {len(windows)} windows")
    for w in windows:
        feats = extract_features_from_window(w)
        print(f"  window length {len(w)} samples -> features shape {feats.shape}")
