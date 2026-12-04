"""
configs/trust_score_config.py

Configuration for the Trust Score Generator. Methodology (per user
decision, since the spec explicitly left this undecided): an
equal-weighted average of each available modality's risk contribution
(same base idea HAEG's own Level 3 "provisional" placeholder already
uses, now formalized as this component's actual job), rescaled to
0-100, MINUS a rule-based penalty when modalities actively contradict
each other (Level 2's "contradicts" edges) — using cross-modal
disagreement as a real, already-computed signal instead of averaging
it away.

Deliberately NOT modality-specific weights and NOT a learned model:
modality-specific weights would mean inventing numbers with no real
calibration data behind them, and a learned model would need a labeled
"true trust score" dataset that doesn't exist. Equal weights is the
same "simplest baseline first" pattern this project has used
throughout (Website Fusion started with equal weights before even
considering a third model). Revisit with real per-modality weights
once Feedback Repository (the next phase) has accumulated enough
verified outcomes to calibrate against real evidence rather than guesses.
"""

# Points (out of TRUST_SCORE_SCALE) deducted per contradicting modality
# pair, scaled by that edge's own weight (the WEAKER of the two
# disagreeing modalities' confidences — see level2_builder.py's
# "agreement_weight" — so two modalities disagreeing while both are
# highly confident costs close to the full amount, while a disagreement
# where one side was unsure costs much less). Multiple contradicting
# pairs stack (summed, not averaged) — more simultaneous internal
# disagreement should mean less overall trust, not a diluted average.
# A starting value, not a derived one — same status as
# level2_builder.py's own CONFIDENCE_CORRELATION_THRESHOLD.
MAX_CONTRADICTION_PENALTY_POINTS = 20.0

# The trust score is always reported on this scale (spec: "e.g. 0-100").
TRUST_SCORE_SCALE = 100.0
