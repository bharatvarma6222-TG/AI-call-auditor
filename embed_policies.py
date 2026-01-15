from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

POLICY_FILE = "policies/compliance_policy.txt"

def load_policies(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return [line.strip() for line in lines if line.strip()]

if __name__ == "__main__":
    policies = load_policies(POLICY_FILE)
    print("Loaded policies:", len(policies))

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(policies)
    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    print("Policy FAISS index created")
    print("Total policy vectors:", index.ntotal)

    # Test search
    query = "Did the agent tell the customer the call is on a record line?"
    q_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(q_embedding, k=2)

    print("\nQuery:", query)
    print("Most relevant policies:")
    for i in indices[0]:
        print("-", policies[i])
