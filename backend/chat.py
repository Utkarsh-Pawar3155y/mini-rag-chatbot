import os
from dotenv import load_dotenv

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

# Load environment variables
load_dotenv()

# Gemini Client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection("dbms_notes")

# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# User Question
question = input("Ask a question: ")

# Convert question into embedding
query_embedding = embedding_model.encode(question)

# Retrieve top 3 chunks
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

context = "\n\n".join(results["documents"][0])

prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context below.

If the answer is not present in the context, say:
'I couldn't find that information in the document.'

Context:
{context}

Question:
{question}
"""

# Gemini Response
response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=prompt,
)

print("\nAnswer:\n")
print(response.text)