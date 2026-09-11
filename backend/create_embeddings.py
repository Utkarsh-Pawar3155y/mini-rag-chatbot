from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Load PDF
loader = PyPDFLoader("data/dbms.pdf")
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Total Chunks: {len(chunks)}")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert each chunk into a vector
embeddings = model.encode(
    [chunk.page_content for chunk in chunks]
)

print("\nEmbedding Shape:", embeddings.shape)

print("\nFirst 10 numbers of first embedding:")

print(embeddings[0][:10])