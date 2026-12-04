"""
llm/explanation_engine.py

Phase 6 — LLM Explanation Engine. The only component in EMDTS that
calls out to a third-party hosted LLM rather than running a locally-
trained TF/Keras model — a deliberate, explicit exception to this
project's TensorFlow-only rule, same category of scoped exception as
the Voice Module's frozen PyTorch Wav2Vec2 backbone.

Per spec: "The LLM never predicts; it only translates HAEG's structured
evidence into natural-language explanations and must not infer or
invent new evidence beyond what HAEG/models provide." This module
enforces that boundary structurally, not just by instruction:
  - Its only input is build_evidence_digest()'s plain-text summary of
    HAEG's own graph — never the raw modality outputs, so there's
    nothing for it to see beyond what HAEG already organized.
  - Its output is constrained to Gemini's structured-output mode
    (ExplanationResponse), so the model can't slip in an extra field
    or a differently-shaped response.
  - It never touches prediction/confidence computation — those values
    are read from HAEG's graph and passed through as-is; this module
    only ever writes to explanation TEXT fields.
There is no code-level fact-checker verifying every generated sentence
traces back to specific supplied evidence — that's a real further step
this doesn't take, flagged as a known limitation rather than silently
assumed solved.
"""

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from EMDTS.configs import llm_config
from EMDTS.llm.prompt_builder import build_evidence_digest, build_family_digest
from EMDTS.llm.schemas import CombinedExplanationResponse, ExplanationResponse

_USER_PROMPT_PREFIX = (
    "Here is the structured evidence for this analysis. Generate the "
    "explanations described in your instructions, using ONLY what is "
    "given below.\n\n"
)


class ExplanationEngine:
    """
    Wraps the Gemini API for turning one build_haeg() result into
    natural-language explanations. Stateless per call — no chat/session
    semantics needed, matching the spec: the LLM receives one HAEG
    snapshot and produces one explanation set, with no memory between
    analyses. One instance can be reused across many .explain() calls.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Args:
            api_key: Gemini API key. Defaults to the
                GEMINI_API_KEY environment variable (see
                configs/llm_config.py's GEMINI_API_KEY_ENV_VAR) —
                never hardcode a real key into code.
            model: overrides configs/llm_config.py's GEMINI_MODEL for
                this instance only.

        Raises:
            ValueError: if no API key is available from either source.
        """
        resolved_key = api_key or os.environ.get(llm_config.GEMINI_API_KEY_ENV_VAR)
        if not resolved_key:
            raise ValueError(
                f"No Gemini API key found. Set the {llm_config.GEMINI_API_KEY_ENV_VAR} "
                "environment variable, or pass api_key= explicitly. Get a free key at "
                "https://aistudio.google.com/apikey"
            )
        self._client = genai.Client(api_key=resolved_key)
        self._model = model or llm_config.GEMINI_MODEL

    def explain(self, haeg_result: Dict[str, Any], trust_score_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Args:
            haeg_result: the dict returned by
                haeg.haeg_pipeline.build_haeg() — must contain "level3"
                and "available_modalities".
            trust_score_result: the dict returned by
                trust_score.trust_score_generator.generate_trust_score(),
                if available. Passed straight through to
                build_evidence_digest() — see that function's docstring
                for how it changes the OVERALL section. Optional so this
                still works standalone if Trust Score Generator hasn't
                been run for this particular analysis.

        Returns:
            {
                "model": "Gemini (<model name>)",
                "website_explanation": str or None,
                "email_explanation": str or None,
                "document_explanation": str or None,
                "voice_explanation": str or None,
                "overall_explanation": str,
                "timestamp": ISO-8601 UTC string,
            }
            Deliberately NOT forced into common/structured_output.py's
            build_model_output() shape — that function requires a real
            float confidence (this component never predicts, so there
            isn't one) and its own docstring explicitly says
            explanation text does not belong in its evidence field
            ("Explanation generation is the LLM Explanation Engine's
            responsibility... not this module's"). Reusing it here
            would both crash and contradict its own documented
            contract, so this returns its own honestly-shaped output
            instead.

            Never raises for API/network failures — falls back to a
            clearly-labeled degraded response instead (see
            _fallback_response), matching this project's project-wide
            "system should never crash" requirement. This is the one
            EMDTS component where that's hardest to fully honor (a
            hosted LLM call can fail in more ways than a local DNS/
            WHOIS lookup — bad key, exhausted daily quota, network
            outage, malformed response), so the fallback is explicit
            and clearly flagged rather than silently substituting
            empty strings.
        """
        digest = build_evidence_digest(haeg_result, trust_score_result)
        prompt = _USER_PROMPT_PREFIX + digest

        parsed, error = self._call_with_retries(prompt, ExplanationResponse, llm_config.SYSTEM_INSTRUCTION)
        timestamp = datetime.now(timezone.utc).isoformat()

        if parsed is None:
            return self._fallback_response(haeg_result, error, timestamp)

        return {
            "model": f"Gemini ({self._model})",
            **parsed.model_dump(),
            "timestamp": timestamp,
        }

    def combine_family(self, primary_case: Dict[str, Any], linked_cases: list) -> Optional[str]:
        """
        Synthesizes the primary case's own already-written explanations
        together with every case linked to it (extra URLs/attachments
        found inside it) into ONE cohesive narrative — a genuinely
        different job from .explain() above (that one translates raw
        HAEG evidence for a single case; this one combines prose that's
        already been written for several related cases), so it uses
        its own digest (build_family_digest, not build_evidence_digest)
        and its own system instruction (COMBINED_SYSTEM_INSTRUCTION,
        not SYSTEM_INSTRUCTION) — sharing only the retry/backoff
        machinery and the underlying Gemini client.

        Args:
            primary_case, linked_cases: dicts from feedback.repository.
                get_case() — same shape build_family_digest() expects.

        Returns:
            The combined explanation text, or None if the Gemini call
            never succeeded (network/quota/parsing failure after all
            retries) — callers should fall back to the primary case's
            own overall_explanation in that case, same "never crash,
            degrade visibly instead" pattern as .explain()'s own
            fallback, just returning None here rather than a whole
            fabricated response dict, since there's already a good,
            real fallback available one level up (the primary's own
            existing overall_explanation) that this doesn't need to
            duplicate.
        """
        digest = build_family_digest(primary_case, linked_cases)
        prompt = _USER_PROMPT_PREFIX + digest

        parsed, error = self._call_with_retries(prompt, CombinedExplanationResponse, llm_config.COMBINED_SYSTEM_INSTRUCTION)
        if parsed is None:
            return None
        return parsed.combined_explanation

    def _call_with_retries(self, prompt: str, response_schema, system_instruction: str) -> Tuple[Optional[Any], Optional[str]]:
        """Returns (parsed response_schema instance, None) on success, or
        (None, last_error_message) if every retry was exhausted."""
        delay = llm_config.BASE_RETRY_DELAY_SECONDS
        last_error = None

        for attempt in range(1, llm_config.MAX_RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=llm_config.TEMPERATURE,
                        max_output_tokens=llm_config.MAX_OUTPUT_TOKENS,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                    ),
                )
                if response.parsed is not None:
                    return response.parsed, None
                # Schema-valid JSON wasn't returned (e.g. truncated by
                # max_output_tokens, or the model returned something
                # that didn't validate) — treat as retryable rather
                # than silently returning nothing.
                last_error = "Response did not parse against the expected schema (possibly truncated)."
            except genai_errors.ClientError as e:
                last_error = f"{type(e).__name__} {getattr(e, 'code', '?')}: {getattr(e, 'message', e)}"
                # 429 (RESOURCE_EXHAUSTED / rate limit) is exactly the
                # case worth retrying with backoff — the free tier's
                # low RPM/RPD makes this an expected occurrence during
                # normal use, not a rare edge case. Any OTHER 4xx (bad
                # API key, malformed request) won't be fixed by
                # retrying, so fail fast instead of burning through all
                # MAX_RETRIES attempts on something retrying can't fix.
                if getattr(e, "code", None) != 429:
                    break
            except genai_errors.ServerError as e:
                last_error = f"{type(e).__name__} {getattr(e, 'code', '?')}: {getattr(e, 'message', e)}"
            except Exception as e:  # network failures, timeouts, etc.
                last_error = f"{type(e).__name__}: {e}"

            if attempt < llm_config.MAX_RETRIES:
                time.sleep(delay)
                delay *= 2

        return None, last_error

    def _fallback_response(
        self, haeg_result: Dict[str, Any], error: Optional[str], timestamp: str
    ) -> Dict[str, Any]:
        """
        Degraded but still-structured response for when the Gemini call
        never succeeded. Deliberately does NOT try to generate
        substitute prose itself — that would blur this component's one
        job (translation only, via the reviewed prompt/schema path)
        with a second, un-reviewed fallback explanation path. Instead
        it plainly states that explanations are unavailable and
        surfaces the real overall verdict HAEG already computed, so a
        caller still gets the actual analysis result even without
        natural-language prose.
        """
        overall_pred = None
        for n in haeg_result["level3"]["nodes"]:
            if n["modality"] is None and n["node_type"] == "prediction":
                overall_pred = n["value"]
                break

        note = "Natural-language explanations are temporarily unavailable"
        note += f" (LLM call failed: {error})." if error else "."

        return {
            "model": f"Gemini ({self._model}) [unavailable]",
            "website_explanation": None,
            "email_explanation": None,
            "document_explanation": None,
            "voice_explanation": None,
            "overall_explanation": (
                f"{note} The underlying analysis still completed: overall verdict "
                f"is '{overall_pred}'. See the HAEG evidence graph for full details."
            ),
            "timestamp": timestamp,
        }
