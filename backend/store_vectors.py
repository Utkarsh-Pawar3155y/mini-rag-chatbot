from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# -------------------------
# Load PDF
# -------------------------
loader = PyPDFLoader("data/dbms.pdf")
documents = loader.load()

# -------------------------
# Split into chunks
# -------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Chunks: {len(chunks)}")

# -------------------------
# Create embeddings
# -------------------------
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

texts = [chunk.page_content for chunk in chunks]

embeddings = model.encode(texts)

# -------------------------
# Create ChromaDB
# -------------------------
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="dbms_notes"
)

# -------------------------
# Store everything
# -------------------------
collection.add(
    ids=[str(i) for i in range(len(texts))],
    documents=texts,
    embeddings=embeddings.tolist()
)

print("Stored successfully!")
print("Total documents:", collection.count())