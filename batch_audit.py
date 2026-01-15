import os
import csv
import json

from audit_pipeline import (
    transcribe_cached,
    clean_text,
    chunk_text,
    check_call_recording,
    check_sensitive_info,
    load_policies,
    retrieve_policies,
    llm_decide,
    TRANSCRIPT_DIR,
    POLICY_FILE
)

AUDIO_DIR = "audio"
REPORTS_DIR = "reports"

def ensure_dirs():
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

def audit_one(audio_path):
    call_id = os.path.splitext(os.path.basename(audio_path))[0]
    transcript_path = os.path.join(TRANSCRIPT_DIR, f"{call_id}.txt")

    # 1) Transcription (cached)
    transcript = transcribe_cached(audio_path, transcript_path)
    cleaned = clean_text(transcript)

    # 2) Chunking
    chunks = chunk_text(cleaned)

    # 3) Rule engine
    rule_results = [
        check_call_recording(chunks),
        check_sensitive_info(chunks)
    ]

    # 4) Policy retrieval
    policies = load_policies(POLICY_FILE)
    policy_query = "recording disclosure, payment, refund, cancellation, sensitive information"
    relevant_policies = retrieve_policies(policies, policy_query)

    # 5) LLM reasoning
    decision_json = llm_decide(chunks, relevant_policies, rule_results)
    decision = json.loads(decision_json)

    # 6) Save report
    report_path = os.path.join(REPORTS_DIR, f"{call_id}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    return {
        "call_id": call_id,
        "overall_compliance": decision.get("overall_compliance"),
        "confidence": decision.get("confidence")
    }

def main():
    ensure_dirs()
    results = []

    for fname in os.listdir(AUDIO_DIR):
        if fname.lower().endswith((".wav", ".mp3")):
            path = os.path.join(AUDIO_DIR, fname)
            print(f"🔍 Auditing: {fname}")
            results.append(audit_one(path))

    # Summary CSV
    summary_path = os.path.join(REPORTS_DIR, "summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["call_id", "overall_compliance", "confidence"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n✅ Batch audit complete")
    print("Reports saved to:", REPORTS_DIR)
    print("Summary:", summary_path)

if __name__ == "__main__":
    main()
