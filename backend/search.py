import chromadb
from sentence_transformers import SentenceTransformer

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("dbms_notes")

# Load the SAME embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# User Question
query = input("Ask a question: ")

# Convert question into embedding
query_embedding = model.encode(query)

# Search
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

print("\nTop Matching Chunks:\n")

for i, document in enumerate(results["documents"][0], start=1):
    print("=" * 60)
    print(f"Result {i}")
    print("=" * 60)
    print(document)
    print()