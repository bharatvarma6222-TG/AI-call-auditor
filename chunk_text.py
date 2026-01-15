import os

TRANSCRIPT_PATH = "transcripts/sample_call.txt"
OUTPUT_PATH = "transcripts/sample_call_chunks.txt"

CHUNK_WORDS = 180  # good starting point

def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def clean(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip()

def chunk_by_words(text, chunk_words):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_words):
        chunk = words[i:i + chunk_words]
        chunks.append(" ".join(chunk))
    return chunks

if __name__ == "__main__":
    raw = load_text(TRANSCRIPT_PATH)
    cleaned = clean(raw)

    chunks = chunk_by_words(cleaned, CHUNK_WORDS)

    os.makedirs("transcripts", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for idx, c in enumerate(chunks):
            f.write(f"CHUNK {idx}\n{c}\n\n")

    print("✅ Chunks created:", len(chunks))
    print("Saved to:", OUTPUT_PATH)
    print("\n--- SAMPLE CHUNK 0 ---\n")
    print(chunks[0])
