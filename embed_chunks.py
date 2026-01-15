from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

CHUNKS_FILE = "transcripts/sample_call_chunks.txt"

def load_chunks(path):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        buffer = []
        for line in f:
            line = line.strip()
            if line.startswith("CHUNK"):
                if buffer:
                    chunks.append(" ".join(buffer))
                    buffer = []
            elif line:
                buffer.append(line)
        if buffer:
            chunks.append(" ".join(buffer))
    return chunks

if __name__ == "__main__":
    chunks = load_chunks(CHUNKS_FILE)
    print("Loaded chunks:", len(chunks))

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print("FAISS index created")
    print("Vector count:", index.ntotal)

    # test search
    query = "food preferences"
    q_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(q_embedding, k=1)

    print("\nQuery:", query)
    print("Most relevant chunk:")
    print(chunks[indices[0][0]])
