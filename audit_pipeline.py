import os
import json
import re
import numpy as np
import faiss

from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# -----------------------
# CONFIG
# -----------------------
AUDIO_FILE = "audio/sample_call.wav"
TRANSCRIPT_DIR = "transcripts"
TRANSCRIPT_FILE = os.path.join(TRANSCRIPT_DIR, "sample_call.txt")
CHUNK_WORDS = 180
POLICY_FILE = "policies/compliance_policy.txt"
TOP_K_POLICIES = 2

# -----------------------
# INIT MODELS
# -----------------------
whisper = WhisperModel("small", device="cpu", compute_type="int8")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = OpenAI()

# -----------------------
# UTILS
# -----------------------
def ensure_dirs():
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

def clean_text(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip().lower()

def chunk_text(text, words=CHUNK_WORDS):
    w = text.split()
    return [" ".join(w[i:i+words]) for i in range(0, len(w), words)]

# -----------------------
# STEP 1: TRANSCRIBE (CACHED)
# -----------------------
def transcribe_cached(audio_path, out_path):
    if os.path.exists(out_path):
        print("✅ Using cached transcript")
        with open(out_path, "r", encoding="utf-8") as f:
            return f.read()

    print("🎙️ Transcribing audio...")
    segments, info = whisper.transcribe(audio_path)
    text = " ".join([s.text for s in segments]).strip()

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    return text

# -----------------------
# STEP 2: RULE ENGINE
# -----------------------
def check_call_recording(chunks):
    kws = ["call is recorded", "call may be recorded", "call may be monitored"]
    for c in chunks:
        for k in kws:
            if k in c:
                return {"rule":"Call Recording Disclosure","status":"PASS","evidence":k}
    return {"rule":"Call Recording Disclosure","status":"FAIL","evidence":None}

def check_sensitive_info(chunks):
    """
    Allowed: asking for credit card number when placing an order.
    Not allowed: asking for password / OTP / CVV.
    """
    forbidden = [r"password", r"\botp\b", r"\bcvv\b"]

    for c in chunks:
        for p in forbidden:
            if re.search(p, c):
                return {"rule":"Sensitive Information Request","status":"FAIL","evidence":p}

    return {"rule":"Sensitive Information Request","status":"PASS","evidence":None}


# -----------------------
# STEP 3: POLICY RETRIEVAL (FAISS)
# -----------------------
def load_policies(path):
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

def retrieve_policies(policies, query, k=TOP_K_POLICIES):
    p_emb = embedder.encode(policies).astype("float32")
    dim = p_emb.shape[1]
    idx = faiss.IndexFlatL2(dim)
    idx.add(p_emb)

    q_emb = embedder.encode([query]).astype("float32")
    _, ids = idx.search(q_emb, k)
    return [policies[i] for i in ids[0]]

# -----------------------
# STEP 4: LLM REASONING
# -----------------------
SYSTEM_PROMPT = """
You are a compliance auditor.
Use ONLY the provided transcript chunks and policy rules.
If evidence is missing, say "Not enough evidence".
Return STRICT JSON only.
"""

def llm_decide(chunks, policies, rule_results):
    payload = {
        "transcript_chunks": chunks,
        "relevant_policies": policies,
        "rule_engine_results": rule_results,
        "task": "Decide overall compliance, list violations with evidence, and give confidence (0-1)."
    }

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":json.dumps(payload)}
        ],
        temperature=0.2
    )
    return resp.choices[0].message.content

# -----------------------
# MAIN PIPELINE
# -----------------------
def main():
    ensure_dirs()

    # 1) Transcription
    transcript = transcribe_cached(AUDIO_FILE, TRANSCRIPT_FILE)
    cleaned = clean_text(transcript)

    # 2) Chunking
    chunks = chunk_text(cleaned)
    print(f"🧩 Chunks: {len(chunks)}")

    # 3) Rules
    rule_results = [
        check_call_recording(chunks),
        check_sensitive_info(chunks)
    ]
    print("📏 Rule results:", rule_results)

    # 4) Policy retrieval (use a focused query)
    policies = load_policies(POLICY_FILE)
    policy_query = " ".join(chunks[:3])  # use first few chunks (or join all if small)
    relevant_policies = retrieve_policies(policies, policy_query, k=TOP_K_POLICIES)


    # 5) LLM reasoning
    decision_json = llm_decide(chunks, relevant_policies, rule_results)

    print("\n🧠 FINAL DECISION (JSON):\n")
    print(decision_json)

    return (decision_json)

def new_func(decision_json):
    return decision_json


if __name__ == "__main__":
    main()
