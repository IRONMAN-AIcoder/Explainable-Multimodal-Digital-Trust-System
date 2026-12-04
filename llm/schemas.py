"""
llm/schemas.py

The LLM Explanation Engine's structured OUTPUT contract, enforced via
Gemini's structured-output support (response_schema in
GenerateContentConfig) rather than hoped for via prompt instructions
alone — the API itself validates the shape of what comes back, so
parsing never has to guess where one modality's explanation ends and
the next begins, or handle a malformed/partial response by hand.
"""

from typing import Optional

from pydantic import BaseModel, Field


class ExplanationResponse(BaseModel):
    """
    One field per modality (null for any modality not analyzed in this
    run) plus a required overall explanation — matches the spec's "LLM
    output: separate Website/Email/Document/Voice explanations plus an
    Overall Trust explanation" exactly.
    """

    website_explanation: Optional[str] = Field(
        default=None,
        description="2-4 sentence explanation of the Website module's verdict, or null if Website wasn't analyzed.",
    )
    email_explanation: Optional[str] = Field(
        default=None,
        description="2-4 sentence explanation of the Email module's verdict, or null if Email wasn't analyzed.",
    )
    document_explanation: Optional[str] = Field(
        default=None,
        description="2-4 sentence explanation of the Document module's verdict, or null if Document wasn't analyzed.",
    )
    voice_explanation: Optional[str] = Field(
        default=None,
        description="2-4 sentence explanation of the Voice module's verdict, or null if Voice wasn't analyzed.",
    )
    overall_explanation: str = Field(
        description="Synthesized explanation of the overall trust verdict across all analyzed modalities, referencing how they agreed or disagreed."
    )


class CombinedExplanationResponse(BaseModel):
    """
    Output contract for the SEPARATE combining call ExplanationEngine.
    combine_family() makes — not ExplanationResponse's job. That call
    translates one case's own HAEG evidence; this one synthesizes
    ALREADY-WRITTEN explanations across a primary case and every case
    linked to it (extra URLs/attachments found inside it) into one
    cohesive narrative, since a person shouldn't have to read N
    separate "overall" paragraphs that each just restate their own
    single verdict in isolation.
    """

    combined_explanation: str = Field(
        description=(
            "One cohesive, plain-English explanation covering the primary analysis and everything "
            "found inside it together — what the input as a whole amounts to, not a list of separate "
            "per-case summaries restated back to back."
        )
    )
