from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the PDF
loader = PyPDFLoader("data/dbms.pdf")
documents = loader.load()

print(f"Total Pages Loaded: {len(documents)}")

# Create the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=120
)

# Split the pages into chunks
chunks = text_splitter.split_documents(documents)

print(f"Total Chunks Created: {len(chunks)}")

# Display the first few chunks
for index, chunk in enumerate(chunks[:3]):
    print("=" * 60)
    print(f"Chunk {index + 1}")
    print("=" * 60)
    print(chunk.page_content)
    print("\nMetadata:", chunk.metadata)
    print()
