"""
email_bilstm_inference.py

Inference pipeline for the Email Module's BiLSTM classifier.

Pipeline: Load model -> Load preprocessing objects (tokenizer, label
encoder) -> Preprocess input (same text_cleaning used at training time)
-> Split into chunks if the email exceeds MAX_SEQUENCE_LENGTH words ->
Predict each chunk -> Aggregate -> Return structured output.

Chunking (multi-window analysis): the trained model only ever sees the
first MAX_SEQUENCE_LENGTH (400) words of whatever text it's given —
anything beyond that was previously silently discarded, meaning a
malicious payload appearing after a long, innocuous-looking opening
could be invisible to the model entirely. Rather than retrain the model
to accept longer input (which risks diluting a short malicious segment
across an average of a much longer benign-looking whole), the SAME
trained model is run independently on each chunk of the email, and
results are aggregated — mirroring the Voice Module's multi-window
inference approach (see voice/inference/voice_conv1d_inference.py) and
using the same design reasoning: independent per-chunk scoring is more
sensitive to a short malicious segment buried in an otherwise-long
benign-looking email than one averaged prediction over everything would
be. Training itself is unchanged — this is an inference-time-only
technique, no retraining required.

Separate from training code, per project spec.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.common.structured_output import build_model_output  # noqa: E402
from EMDTS.configs.email_config import (  # noqa: E402
    EMAIL_BILSTM_MODEL_PATH,
    EMAIL_LABEL_ENCODER_PATH,
    EMAIL_TOKENIZER_PATH,
    MODEL_NAME_EMAIL_BILSTM,
    OOV_TOKEN,
)
from EMDTS.email.preprocessing.text_cleaning import clean_email_text  # noqa: E402
from EMDTS.email.preprocessing.tokenizer_utils import (  # noqa: E402
    load_tokenizer,
    split_text_into_chunks,
    texts_to_padded_sequences,
)

# How many of a chunk's most-impactful words to report as evidence.
# Kept small and fixed rather than tuned: this is a display cap for
# HAEG/the LLM Explanation Engine, not a modeling hyperparameter, so
# there's no accuracy tradeoff to optimize — just enough to give a
# concrete "why", without dumping every word.
TOP_WORDS_PER_CHUNK = 6


class EmailBiLSTMPredictor:
    """
    Loads the trained Email BiLSTM and its preprocessing artifacts once,
    then serves predictions for arbitrary subject/body pairs — including
    emails longer than MAX_SEQUENCE_LENGTH words, via chunked analysis.

    Raises FileNotFoundError at construction time if the model or any
    required preprocessing artifact has not been trained/saved yet.
    """

    def __init__(
        self,
        model_path: str = EMAIL_BILSTM_MODEL_PATH,
        tokenizer_path: str = EMAIL_TOKENIZER_PATH,
        label_encoder_path: str = EMAIL_LABEL_ENCODER_PATH,
    ):
        for path, name in [
            (model_path, "model"),
            (tokenizer_path, "tokenizer"),
            (label_encoder_path, "label encoder"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required Email Module {name} artifact not found at "
                    f"{path}. Run email/training/train_email_bilstm.py first."
                )

        self.model = keras.models.load_model(model_path)
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.label_encoder = joblib.load(label_encoder_path)

        classes_lower = [str(c).lower() for c in self.label_encoder.classes_]
        self._phishing_index = (
            classes_lower.index("phishing") if "phishing" in classes_lower else None
        )

    def _predict_chunks(self, chunks: List[str]) -> np.ndarray:
        """
        Run the model on every chunk in ONE batched call (not one call
        per chunk — batching is meaningfully faster and avoids the
        per-call overhead that made naive one-at-a-time inference slow
        elsewhere in this project).

        Returns:
            Array of shape (len(chunks),) with each chunk's phishing
            probability. If the label encoder's classes don't include a
            "phishing" class name, returns each chunk's max-class
            probability instead (defensive fallback, should not happen
            given this module is binary Legitimate/Phishing).
        """
        padded = texts_to_padded_sequences(self.tokenizer, chunks)
        probs = self.model.predict(padded, verbose=0)  # shape (n_chunks, 2), softmax

        if self._phishing_index is not None:
            return probs[:, self._phishing_index]
        return probs.max(axis=1)

    def _compute_top_words(self, chunk: str, chunk_prob: float) -> List[Dict[str, Any]]:
        """
        Real, model-grounded word-importance evidence for one chunk, via
        leave-one-word-out occlusion: mask each word position in turn
        (replace it with the tokenizer's own OOV_TOKEN, which keeps
        sequence length/alignment unchanged rather than shifting every
        later word's position), re-run THIS trained model, and measure
        how much its phishing probability actually moved.

        This is deliberately NOT a curated suspicious-word list — a
        hand-picked list would show what phishing "usually" looks like,
        not what this specific model, on this specific input, actually
        keyed on. Occlusion measures the real thing. It's also not a new
        technique for this project: the Website Module's false-positive
        diagnosis used the same idea (replacing one scaled feature at a
        time with its training-mean value and re-predicting) to test
        whether any single feature could move a saturated prediction.

        Args:
            chunk: one already-chunked, cleaned text string (a single
                element of split_text_into_chunks' output).
            chunk_prob: that chunk's own phishing_probability, already
                computed by _predict_chunks — passed in rather than
                recomputed, so this function does one extra batched
                forward pass (all masked variants together), not two.

        Returns:
            Up to TOP_WORDS_PER_CHUNK {"label": word, "value": delta}
            dicts, ranked by |delta| descending. delta = chunk_prob -
            masked_prob: positive means removing that word LOWERED the
            phishing probability (the word was pushing toward
            Phishing); negative means removing it RAISED the
            probability (the word was pushing toward Legitimate).
            Empty list for a chunk with no words (shouldn't happen in
            practice — split_text_into_chunks never emits an empty
            chunk from non-empty text — but handled rather than assumed).
        """
        words = chunk.split()
        if len(words) < 2:
            # Nothing meaningful to occlude in isolation — a 0- or
            # 1-word chunk's entire content IS the chunk; masking its
            # only word just measures the model's OOV-input behavior,
            # not word importance.
            return []

        masked_variants = []
        for i in range(len(words)):
            masked_words = words.copy()
            masked_words[i] = OOV_TOKEN
            masked_variants.append(" ".join(masked_words))

        masked_probs = self._predict_chunks(masked_variants)
        deltas = chunk_prob - masked_probs  # positive = word pushed toward Phishing

        ranked_indices = np.argsort(-np.abs(deltas))[:TOP_WORDS_PER_CHUNK]
        return [
            {"label": words[i], "value": round(float(deltas[i]), 6)}
            for i in ranked_indices
        ]

    def predict(self, subject: Optional[str], body: Optional[str]) -> Dict[str, Any]:
        """
        Run the full inference pipeline for a single email, including
        chunked analysis if it exceeds MAX_SEQUENCE_LENGTH words.

        Args:
            subject: Email subject line (may be empty/None).
            body: Email body text (may be empty/None).

        Returns:
            A structured output dict matching the canonical EMDTS schema.
            evidence.chunk_predictions lists every chunk's own phishing
            probability, so a short suspicious segment inside a long
            email is visible even if it doesn't dominate the overall
            average — same transparency principle used for Voice's
            window_predictions.
        """
        cleaned_text = clean_email_text(subject, body)
        chunks = split_text_into_chunks(cleaned_text)

        chunk_probs = self._predict_chunks(chunks)
        chunk_predictions = [
            {
                "chunk_index": i,
                "word_count": len(chunk.split()),
                "phishing_probability": round(float(p), 6),
                "top_words": self._compute_top_words(chunk, float(p)),
            }
            for i, (chunk, p) in enumerate(zip(chunks, chunk_probs))
        ]

        mean_phishing_probability = float(chunk_probs.mean())
        max_phishing_probability = float(chunk_probs.max())

        # Final verdict uses the MAX across chunks: a security-conservative
        # choice — if even one chunk of a long email looks like phishing,
        # the whole email is flagged, rather than letting a short
        # malicious segment get diluted by averaging against several
        # innocuous chunks. mean_phishing_probability is still reported
        # for transparency/comparison.
        is_phishing = max_phishing_probability >= 0.5
        if self._phishing_index is not None:
            predicted_label = self.label_encoder.classes_[
                self._phishing_index if is_phishing else 1 - self._phishing_index
            ]
        else:
            # Defensive fallback if no class is literally named "phishing"
            # (shouldn't happen for this binary Legitimate/Phishing module).
            predicted_label = self.label_encoder.classes_[int(is_phishing)]

        confidence = (
            max_phishing_probability if is_phishing else 1.0 - max_phishing_probability
        )

        evidence = {
            "cleaned_text_preview": cleaned_text[:200],
            "num_chunks": len(chunks),
            "total_word_count": len(cleaned_text.split()),
            "was_chunked": len(chunks) > 1,
            "mean_phishing_probability": round(mean_phishing_probability, 6),
            "max_phishing_probability": round(max_phishing_probability, 6),
            "chunk_predictions": chunk_predictions,
            "class_names": list(self.label_encoder.classes_),
        }

        return build_model_output(
            model_name=MODEL_NAME_EMAIL_BILSTM,
            prediction=str(predicted_label),
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    predictor = EmailBiLSTMPredictor()
    sample_subject = "Grab PPIs with Ather Energy - Registrations end in a few hours!"
    sample_body =""" Hi Mohamed,

Registrations for Ather Community Day: Student Edition close in just a few hours.

Register Now
What to expect at Ather Community Day

• PPI opportunity with Ather
• Fireside chats with industry leaders
• Deep-dive sessions with Ather engineers & designers
• R&D project showcases and a look at upcoming innovations
• Design & Engineering Experience Zones featuring Ather’s latest products

Event Details:

• Date: 29th-30th August
• Time: 9 AM
• Location: KTPO, Whitefield, Bengaluru
• Passes: ₹99 (Includes full event access + Lunch)

See you there,
Team Unstop

At Unstop, we're committed to helping you discover opportunities that match your ambitions and support your growth journey. You're receiving this email because you joined our platform, explored opportunities, or subscribed to updates from us. If you'd prefer not to receive these emails anymore, you can unsubscribe anytime, and we'll ensure you stop receiving such communications while still allowing you to access your account and opportunities on the platform. You can also choose to manage your preferences to control the type of updates you'd like to receive from us."""
    result = predictor.predict(sample_subject, sample_body)
    print(json.dumps(result, indent=2))
