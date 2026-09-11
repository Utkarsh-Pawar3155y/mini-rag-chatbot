from fastapi import FastAPI

# Create a FastAPI application
app = FastAPI()

# Home Route
@app.get("/")
def home():
    return {
        "message": "Welcome to Mini RAG Chatbot!"
    }