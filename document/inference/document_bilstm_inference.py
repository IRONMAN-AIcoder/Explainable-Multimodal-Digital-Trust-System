"""
document_bilstm_inference.py

Inference pipeline for the Document Module's character-level BiLSTM.

Pipeline: Load model -> Load preprocessing objects (tokenizer, label
encoder) -> Detect format -> Extract text (visible content + macros/
keywords/scripts) -> Clean -> Split into chunks if the document exceeds
MAX_SEQUENCE_LENGTH characters -> Predict each chunk -> Aggregate ->
Return structured output.

Chunking uses the same design as Email's multi-chunk inference (see
email/inference/email_bilstm_inference.py) and Voice's multi-window
inference: the trained model only ever sees the first
MAX_SEQUENCE_LENGTH characters of a document's extracted content.
Rather than retrain for longer input, the same trained model runs
independently on each chunk, and results are aggregated.

Unlike Email (which uses MAX across chunks), the final verdict here
uses MEAN — a deliberate, evidence-based deviation, not an
inconsistency. A diagnostic run against 1,200 real local files found
max-aggregation caused severe false positives specifically for this
module (56.2% FPR overall, Excel/HTML near or below coin-flip
accuracy), driven by single anomalous chunks overriding an otherwise
clearly-benign document. Mean cut FPR to 7.5% at a real but smaller
cost to false-negative rate (3.9% -> 13.9%). See
diagnose_false_positives.py / compare_aggregation_strategies.py for
the full methodology, and predict() below for the exact numbers.
max_malicious_probability is still computed and reported in evidence
for analyst visibility, even though it no longer drives the automatic
verdict.

Separate from training code, per project spec.
"""

import json
import os
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.common.structured_output import build_model_output  # noqa: E402
from EMDTS.configs.document_config import (  # noqa: E402
    DOCUMENT_BILSTM_MODEL_PATH,
    DOCUMENT_LABEL_ENCODER_PATH,
    DOCUMENT_TOKENIZER_PATH,
    FORMAT_EXTENSIONS,
    MODEL_NAME_DOCUMENT_BILSTM,
    OOV_TOKEN,
)
from EMDTS.document.preprocessing.extractors import extract_document_text  # noqa: E402
from EMDTS.document.preprocessing.text_cleaning import clean_document_text  # noqa: E402
from EMDTS.document.preprocessing.tokenizer_utils import (  # noqa: E402
    load_tokenizer,
    split_text_into_chunks,
    texts_to_padded_sequences,
)


# How many of a chunk's most-impactful character segments to report as
# evidence — mirrors Email's TOP_WORDS_PER_CHUNK; same reasoning: a
# display cap for HAEG/the LLM, not a modeling hyperparameter.
TOP_SEGMENTS_PER_CHUNK = 6

# Sliding occlusion window size, in characters. Deliberately NOT
# whitespace-delimited "words" (unlike Email) — this module is
# character-level specifically because obfuscated macro/script content
# doesn't tokenize meaningfully into words (see
# document/preprocessing/tokenizer_utils.py's own docstring), so
# occlusion has to work the same way the model itself reads the input:
# as a raw character stream. ~30 characters is enough to cover a short
# suspicious token (e.g. "Shell.Application", "eval(", "=EXEC(") without
# so many windows per chunk that occlusion cost balloons.
OCCLUSION_WINDOW_CHARS = 30


def detect_format(file_path: str) -> str:
    """
    Determine which extractor to use based on file extension.

    Raises:
        ValueError: if the extension doesn't match any supported format.
    """
    ext = os.path.splitext(file_path)[1].lower()
    for fmt, extensions in FORMAT_EXTENSIONS.items():
        if ext in extensions:
            return fmt
    raise ValueError(
        f"Unsupported file extension {ext!r} for {file_path}. "
        f"Supported: {FORMAT_EXTENSIONS}"
    )


class DocumentBiLSTMPredictor:
    """
    Loads the trained Document BiLSTM and its preprocessing artifacts
    once, then serves predictions for arbitrary document files —
    including documents whose extracted content exceeds
    MAX_SEQUENCE_LENGTH characters, via chunked analysis.

    Raises FileNotFoundError at construction time if the model or any
    required preprocessing artifact has not been trained/saved yet.
    """

    def __init__(
        self,
        model_path: str = DOCUMENT_BILSTM_MODEL_PATH,
        tokenizer_path: str = DOCUMENT_TOKENIZER_PATH,
        label_encoder_path: str = DOCUMENT_LABEL_ENCODER_PATH,
    ):
        for path, name in [
            (model_path, "model"),
            (tokenizer_path, "tokenizer"),
            (label_encoder_path, "label encoder"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required Document Module {name} artifact not found at "
                    f"{path}. Run document/training/train_document_bilstm.py first."
                )

        self.model = keras.models.load_model(model_path)
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.label_encoder = joblib.load(label_encoder_path)

        classes_lower = [str(c).lower() for c in self.label_encoder.classes_]
        self._malicious_index = (
            classes_lower.index("malicious") if "malicious" in classes_lower else None
        )

    def _predict_chunks(self, chunks: List[str]) -> np.ndarray:
        """Run the model on every chunk in one batched call."""
        padded = texts_to_padded_sequences(self.tokenizer, chunks)
        probs = self.model.predict(padded, verbose=0)  # shape (n_chunks, 2), softmax

        if self._malicious_index is not None:
            return probs[:, self._malicious_index]
        return probs.max(axis=1)

    def _compute_top_segments(self, chunk: str, chunk_prob: float) -> List[Dict[str, Any]]:
        """
        Real, model-grounded evidence for one chunk, via sliding
        character-window occlusion — the character-level equivalent of
        Email's leave-one-word-out approach (see
        email/inference/email_bilstm_inference.py's
        _compute_top_words for the shared reasoning on why occlusion,
        not a curated keyword/pattern list). Non-overlapping windows of
        OCCLUSION_WINDOW_CHARS characters are masked one at a time
        (replaced with this module's own OOV_TOKEN, repeated — keeps
        sequence length/alignment unchanged, same reasoning as Email's
        single-OOV-token substitution), the trained model re-scores each
        masked variant, and whichever windows moved the malicious
        probability most are reported — as the ACTUAL original
        substring, not the masked one, so the evidence is readable.

        Args:
            chunk: one already-chunked, cleaned text string (a single
                element of split_text_into_chunks' output).
            chunk_prob: that chunk's own malicious_probability, already
                computed by _predict_chunks.

        Returns:
            Up to TOP_SEGMENTS_PER_CHUNK {"label": substring, "value": delta}
            dicts, ranked by |delta| descending. delta = chunk_prob -
            masked_prob: positive means removing that segment LOWERED
            the malicious probability (it was pushing toward
            Malicious); negative means the opposite. Empty list for a
            chunk too short to occlude meaningfully.
        """
        if len(chunk) < 2:
            return []

        window = OCCLUSION_WINDOW_CHARS
        starts = list(range(0, len(chunk), window))
        if len(starts) < 2:
            # Chunk is smaller than one window — nothing to isolate
            # within it; masking the whole chunk would just measure
            # "no text at all" behavior, not segment importance.
            return []

        # Build every candidate window, but drop any whose visible text
        # is blank (pure whitespace/newlines — extracted HTML/document
        # text is full of these) BEFORE ranking, not after. A blank
        # window still gets a real (usually tiny, near-identical-across-
        # several-blank-windows) delta from occlusion, since removing it
        # changes the character stream slightly either way — but that
        # delta describes "what happens when you delete some whitespace",
        # which isn't evidence a reader can act on, and left in, these
        # uninformative candidates were winning top-K slots by sheer
        # volume (a long chunk has many blank stretches) and crowding
        # out the substrings that actually mean something. This was the
        # source of nodes rendering as a bare, unlabeled number, and of
        # several nodes showing near-identical tiny values — both were
        # the same root cause, not two separate problems.
        candidates = []  # (segment_text, display_text, masked_variant)
        for start in starts:
            end = min(start + window, len(chunk))
            segment = chunk[start:end]
            display = " ".join(segment.split())
            if not display:
                continue
            masked_variant = chunk[:start] + OOV_TOKEN * (end - start) + chunk[end:]
            candidates.append((display, masked_variant))

        if not candidates:
            return []

        displays, masked_variants = zip(*candidates)
        masked_probs = self._predict_chunks(list(masked_variants))
        deltas = chunk_prob - masked_probs  # positive = segment pushed toward Malicious

        ranked_indices = np.argsort(-np.abs(deltas))[:TOP_SEGMENTS_PER_CHUNK]
        return [
            {"label": displays[i], "value": round(float(deltas[i]), 6)}
            for i in ranked_indices
        ]

    def predict(self, file_path: str) -> Dict[str, Any]:
        """
        Run the full inference pipeline for a single document file.

        Args:
            file_path: Path to a .docx/.docm/.doc, .xlsx/.xlsm/.xls,
                .html/.htm, or .pdf file.

        Returns:
            A structured output dict matching the canonical EMDTS
            schema. evidence.chunk_predictions lists every chunk's own
            malicious probability, same transparency principle used for
            Email's chunk_predictions and Voice's window_predictions.
        """
        doc_format = detect_format(file_path)
        raw_text = extract_document_text(file_path, doc_format)
        cleaned_text = clean_document_text(raw_text)

        if not cleaned_text.strip():
            # Extraction produced nothing usable — report this explicitly
            # rather than silently predicting on an empty/padding-only
            # sequence, which would be a meaningless verdict.
            evidence = {
                "format": doc_format,
                "extraction_produced_no_text": True,
                "num_chunks": 0,
            }
            return build_model_output(
                model_name=MODEL_NAME_DOCUMENT_BILSTM,
                prediction="Unknown",
                confidence=0.0,
                evidence=evidence,
            )

        chunks = split_text_into_chunks(cleaned_text)
        chunk_probs = self._predict_chunks(chunks)
        chunk_predictions = [
            {
                "chunk_index": i,
                "char_count": len(chunk),
                "malicious_probability": round(float(p), 6),
                "top_segments": self._compute_top_segments(chunk, float(p)),
            }
            for i, (chunk, p) in enumerate(zip(chunks, chunk_probs))
        ]

        mean_malicious_probability = float(chunk_probs.mean())
        max_malicious_probability = float(chunk_probs.max())

        # Final verdict uses MEAN across chunks — a deliberate,
        # evidence-based DEVIATION from the Email Module's max-based
        # approach (see email/inference/email_bilstm_inference.py).
        # This isn't an inconsistency: a diagnostic run against 1,200
        # real local files (see diagnose_false_positives.py and
        # compare_aggregation_strategies.py) found max-aggregation was
        # causing severe false positives here specifically — 56.2%
        # false-positive rate overall, with Excel/HTML approaching or
        # exceeding coin-flip accuracy (95.3%/86.7% FPR) — driven by
        # single anomalous chunks (e.g. internal ZIP/container metadata
        # picked up by the raw-strings fallback) overriding an
        # otherwise clearly-benign document. Switching to mean cut FPR
        # to 7.5% (Excel: 95.3%->0%, HTML: 86.7%->17.3%) at a real but
        # smaller cost: false-negative rate rose from 3.9% to 13.9%.
        # In absolute terms on that sample: ~292 false positives
        # prevented for ~60 additional missed malicious documents — a
        # trade judged favorable, though genuinely a trade, not a free
        # improvement. max_malicious_probability is still computed and
        # reported below for analyst visibility even though it no
        # longer drives the automatic verdict.
        is_malicious = mean_malicious_probability >= 0.5
        if self._malicious_index is not None:
            predicted_label = self.label_encoder.classes_[
                self._malicious_index if is_malicious else 1 - self._malicious_index
            ]
        else:
            predicted_label = self.label_encoder.classes_[int(is_malicious)]

        confidence = (
            mean_malicious_probability if is_malicious else 1.0 - mean_malicious_probability
        )

        evidence = {
            "format": doc_format,
            "extraction_produced_no_text": False,
            "cleaned_text_preview": cleaned_text[:200],
            "num_chunks": len(chunks),
            "total_char_count": len(cleaned_text),
            "was_chunked": len(chunks) > 1,
            "mean_malicious_probability": round(mean_malicious_probability, 6),
            "max_malicious_probability": round(max_malicious_probability, 6),
            "chunk_predictions": chunk_predictions,
            "class_names": list(self.label_encoder.classes_),
        }

        return build_model_output(
            model_name=MODEL_NAME_DOCUMENT_BILSTM,
            prediction=str(predicted_label),
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python document_bilstm_inference.py <path_to_document>")
        sys.exit(1)
    predictor = DocumentBiLSTMPredictor()
    result = predictor.predict(sys.argv[1])
    print(json.dumps(result, indent=2))
