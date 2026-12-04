"""
test_all_combinations.py

Comprehensive visual test of HAEG: draws each modality's Level 1
evidence graph once (Level 1 never changes based on what ELSE is
present — spec explicitly says "no cross-modality interaction"), then
draws the Level 3 Unified Trust Graph for EVERY non-empty combination
of whichever modalities you provide input for — this is where the
"Adaptive" in HAEG's name actually shows: the unified graph's shape and
relationships genuinely change depending on which modalities are
available.

Every modality is independently optional — provide input for 1, 2, 3,
or all 4; the script only draws combinations of the ones you actually
gave it. All predictions come from your REAL trained models — nothing
here is synthetic or a stand-in.

Usage (any subset of these flags — at least one required):
    python EMDTS/haeg/test_all_combinations.py \\
        --url "https://example.com" \\
        --email-subject "Subject line here" --email-body "Body text here" \\
        --document "path/to/your/file.docx" \\
        --audio "path/to/your/file.wav"

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import argparse
import itertools
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "haeg_visualizations")


def gather_real_outputs(
    url: str = None,
    email_subject: str = None,
    email_body: str = None,
    document_path: str = None,
    audio_path: str = None,
    keep_website_screenshot: bool = False,
) -> dict:
    """
    Gather one real structured output per modality YOU provided input
    for. Any modality left as None (no corresponding argument given) is
    simply skipped — not an error, matching HAEG's own graceful
    degradation.

    keep_website_screenshot: passed straight through to
        WebsiteModulePipeline.analyze() — when True and a screenshot was
        captured, outputs["website"]["screenshot_path"] points at it and
        the CALLER becomes responsible for eventually deleting it (see
        website.preprocessing.screenshot_capture.delete_screenshot).
        Defaults to False, the exact prior behavior, so every existing
        caller is unaffected.
    """
    outputs = {}

    if url:
        print(f"Gathering Website prediction for {url}...", flush=True)
        from EMDTS.website.inference.website_fusion import WebsiteModulePipeline
        # Use the real top-level Website pipeline (URL model + Screenshot
        # model, fused) — not URLMLPPredictor + fuse_predictions(...,
        # screenshot_output=None) directly, which was silently skipping
        # the Screenshot Model every single run regardless of whether a
        # screenshot was actually capturable. WebsiteModulePipeline
        # already implements graceful degradation (falls back to
        # URL-only and records why if the headless browser/screenshot
        # capture fails), so this is strictly more complete with no new
        # failure mode.
        outputs["website"] = WebsiteModulePipeline().analyze(url, keep_screenshot=keep_website_screenshot)

    if email_subject or email_body:
        print("Gathering Email prediction...", flush=True)
        from EMDTS.email.inference.email_bilstm_inference import EmailBiLSTMPredictor
        outputs["email"] = EmailBiLSTMPredictor().predict(
            subject=email_subject or "", body=email_body or "",
        )

    if audio_path:
        if not os.path.exists(audio_path):
            print(f"  WARNING: audio file not found at {audio_path!r} — skipping Voice.", flush=True)
        else:
            print(f"Gathering Voice prediction for {audio_path}...", flush=True)
            from EMDTS.voice.inference.voice_conv1d_inference import VoiceConv1DPredictor
            outputs["voice"] = VoiceConv1DPredictor().predict(audio_path)

    if document_path:
        if not os.path.exists(document_path):
            print(f"  WARNING: document not found at {document_path!r} — skipping Document.", flush=True)
        else:
            print(f"Gathering Document prediction for {document_path}...", flush=True)
            from EMDTS.document.inference.document_bilstm_inference import DocumentBiLSTMPredictor
            outputs["document"] = DocumentBiLSTMPredictor().predict(document_path)

    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="A URL to analyze with the Website module")
    parser.add_argument("--email-subject", help="Email subject line to analyze with the Email module")
    parser.add_argument("--email-body", help="Email body text to analyze with the Email module")
    parser.add_argument(
        "--email-body-file",
        help="Path to a text file containing the email body instead of --email-body — use this "
             "for real emails, since they often contain quote characters that break when pasted "
             "directly into a shell argument (PowerShell in particular treats an embedded \" as "
             "closing the string early).",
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
    from EMDTS.haeg.level1_builder import (
        build_document_evidence_graph, build_email_evidence_graph,
        build_voice_evidence_graph, build_website_evidence_graph,
    )
    from EMDTS.haeg.visualize_graph import draw_graph

    outputs = gather_real_outputs(
        url=args.url, email_subject=args.email_subject, email_body=email_body,
        document_path=args.document, audio_path=args.audio,
    )
    available_modalities = list(outputs.keys())
    print(f"\nAvailable modalities for this run: {available_modalities}\n", flush=True)

    if not available_modalities:
        print("None of the requested modalities produced usable output — nothing to draw.")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Each modality's Level 1 graph, drawn once ---
    level1_builders = {
        "website": build_website_evidence_graph, "email": build_email_evidence_graph,
        "document": build_document_evidence_graph, "voice": build_voice_evidence_graph,
    }
    print("=== Drawing Level 1 graphs (one per available modality) ===", flush=True)
    for modality in available_modalities:
        graph = level1_builders[modality](outputs[modality])
        out_path = os.path.join(OUTPUT_DIR, f"level1_{modality}.png")
        draw_graph(graph.to_dict(), f"{modality.title()} — Level 1 Evidence Graph", out_path)
        print(f"  Saved {out_path}", flush=True)

    # --- Level 3 Unified Trust Graph, for every non-empty combination ---
    print(f"\n=== Drawing Level 3 graphs for every combination of {available_modalities} ===", flush=True)
    combo_count = 0
    for r in range(1, len(available_modalities) + 1):
        for combo in itertools.combinations(available_modalities, r):
            combo_count += 1
            kwargs = {f"{m}_output": outputs[m] for m in combo}
            result = build_haeg(**kwargs)

            combo_label = "+".join(m.title() for m in combo)
            out_path = os.path.join(
                OUTPUT_DIR, f"level3_combo_{combo_count:02d}_{'_'.join(combo)}.png"
            )
            overall_pred = next(
                n["value"] for n in result["level3"]["nodes"] if n["node_id"] == "overall_prediction"
            )
            overall_conf = next(
                n["value"] for n in result["level3"]["nodes"] if n["node_id"] == "overall_trust_confidence"
            )
            title = (
                f"Level 3 Unified Trust Graph — {combo_label}\n"
                f"Overall: {overall_pred} (risk probability: {overall_conf})"
            )
            draw_graph(result["level3"], title, out_path)
            print(f"  [{combo_count}/{2**len(available_modalities)-1}] {combo_label} "
                  f"-> {overall_pred} ({overall_conf}) -> {out_path}", flush=True)

    print(f"\nDone. {combo_count} combinations drawn, plus {len(available_modalities)} "
          f"Level 1 graphs. All saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
