"""
test_trust_score.py

End-to-end test of the Trust Score Generator: builds a real HAEG
result from whichever modality inputs you provide (reusing
haeg/test_all_combinations.py's gather_real_outputs — no duplicated
input-gathering logic), then runs generate_trust_score() on it and
prints the full breakdown.

Unlike llm/test_explanation_engine.py, this needs NO API key and makes
no network calls — Trust Score Generator is pure arithmetic over
HAEG's own graph, so this is the fastest way to sanity-check it against
your real trained models.

Usage (any subset of these flags — at least one required, same as
test_all_combinations.py and test_explanation_engine.py):
    python EMDTS/trust_score/test_trust_score.py \\
        --url "https://example.com" \\
        --email-subject "Subject line here" --email-body "Body text here" \\
        --document "path/to/your/file.docx" \\
        --audio "path/to/your/file.wav"
(--email-body-file also accepted, same as the other two scripts, for
real emails with quote characters that break shell arguments.)

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="A URL to analyze with the Website module")
    parser.add_argument("--email-subject", help="Email subject line to analyze with the Email module")
    parser.add_argument("--email-body", help="Email body text to analyze with the Email module")
    parser.add_argument(
        "--email-body-file",
        help="Path to a text file containing the email body instead of --email-body — use this "
             "for real emails with quote characters that break shell arguments.",
    )
    parser.add_argument("--document", help="Path to a document file (.docx/.xlsx/.html/.pdf) to analyze")
    parser.add_argument("--audio", help="Path to an audio file to analyze with the Voice module")
    args = parser.parse_args()

    if not any([args.url, args.email_subject, args.email_body, args.email_body_file, args.document, args.audio]):
        parser.error("Provide input for at least one modality — see --help for the available flags.")

    if args.email_body and args.email_body_file:
        parser.error("Provide either --email-body or --email-body-file, not both.")

    email_body = args.email_body
    if args.email_body_file:
        with open(args.email_body_file, "r", encoding="utf-8") as f:
            email_body = f.read()

    from EMDTS.haeg.haeg_pipeline import build_haeg
    from EMDTS.haeg.test_all_combinations import gather_real_outputs
    from EMDTS.trust_score.trust_score_generator import generate_trust_score

    outputs = gather_real_outputs(
        url=args.url, email_subject=args.email_subject, email_body=email_body,
        document_path=args.document, audio_path=args.audio,
    )
    if not outputs:
        print("None of the requested modalities produced usable output — nothing to score.")
        sys.exit(1)

    print(f"\nAvailable modalities for this run: {list(outputs.keys())}\n", flush=True)

    haeg_result = build_haeg(
        website_output=outputs.get("website"), email_output=outputs.get("email"),
        document_output=outputs.get("document"), voice_output=outputs.get("voice"),
    )

    result = generate_trust_score(haeg_result)

    print("=== TRUST SCORE RESULT ===")
    print(json.dumps(result, indent=2))
    print(
        f"\nFinal trust score: {result['trust_score']:.2f} / {result['scale']:.0f} "
        f"(base {result['base_trust_score']:.2f}, "
        f"contradiction penalty -{result['contradiction_penalty_points']:.2f})"
    )


if __name__ == "__main__":
    main()
