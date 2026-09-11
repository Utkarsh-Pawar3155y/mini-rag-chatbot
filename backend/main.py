import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any, Tuple

import chromadb
from dotenv import load_dotenv

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai

import document_registry
import auth
import hr_requests
import hr_knowledge
import email_service
import hybrid_retrieval

# ============================================================
# SETUP & CONFIGURATION
# ============================================================

load_dotenv()

app = FastAPI(
    title="Mini HR RAG Chatbot Backend",
    description="Role-Based Multi-Document HR Policy RAG Assistant with Ask HR & Reusable Approved Knowledge"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "data", "documents")
os.makedirs(DOCUMENTS_DIR, exist_ok=True)

# Initialize persistent SQLite databases
document_registry.init_db()
auth.init_user_db()
auth.seed_default_users()
hr_requests.init_requests_db()
hr_knowledge.init_knowledge_db()

# RAG Relevance Threshold Configuration (L2 distance on unit embeddings: lower is closer)
RAG_MAX_DISTANCE_THRESHOLD = float(os.getenv("RAG_MAX_DISTANCE_THRESHOLD", "1.20"))
RAG_MIN_RELEVANCE_SCORE = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.40"))
RAG_RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "hybrid").lower()

# ============================================================
# EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# ============================================================
# CHROMA DATABASE COLLECTIONS
# ============================================================

client = chromadb.PersistentClient(
    path=os.path.join(os.path.dirname(__file__), "chroma_db")
)
policy_collection = client.get_or_create_collection(name="pdf_data")
knowledge_collection = client.get_or_create_collection(name="approved_hr_knowledge")

# Backward compatibility alias
collection = policy_collection

# ============================================================
# GEMINI CLIENT
# ============================================================

gemini = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)

# ============================================================
# USER-ISOLATED CONVERSATION MEMORY
# ============================================================

user_conversations: Dict[str, List[Dict[str, str]]] = {}
MAX_HISTORY = 10


def get_user_history(user_id: str) -> List[Dict[str, str]]:
    """Retrieves conversation history for a specific authenticated user."""
    return user_conversations.setdefault(user_id, [])


def append_user_history(user_id: str, question: str, answer: str):
    """Appends a turn to the user's isolated conversation history."""
    history = get_user_history(user_id)
    history.append({"question": question, "answer": answer})
    if len(history) > MAX_HISTORY:
        history.pop(0)


def clear_user_history(user_id: str):
    """Clears conversation memory for a specific authenticated user."""
    user_conversations[user_id] = []


# ============================================================
# REQUEST & RESPONSE MODELS
# ============================================================

class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    question: str


class CreateHRTicketRequest(BaseModel):
    question: str
    search_query: Optional[str] = ""
    retrieved_context: Optional[str] = ""
    sources: Optional[List[Dict[str, Any]]] = None


class HRRespondTicketRequest(BaseModel):
    response: str
    status: Optional[str] = "Resolved"
    save_as_knowledge: Optional[bool] = False
    knowledge_type: Optional[str] = "general_policy"


class CreateHRKnowledgeRequest(BaseModel):
    question: str
    answer: str
    source_request_id: Optional[str] = None
    source_document_id: Optional[str] = None
    source_document_version: Optional[int] = None
    knowledge_type: Optional[str] = "general_policy"
    status: Optional[str] = "approved"


class UpdateHRKnowledgeRequest(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    status: Optional[str] = None
    knowledge_type: Optional[str] = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def sync_chroma_document_status(document_id: str, doc_status: str):
    """Updates chunk metadata status in ChromaDB pdf_data for a specific document_id."""
    try:
        col = client.get_or_create_collection(name="pdf_data")
        matching = col.get(where={"document_id": document_id})
        if matching and matching.get("ids"):
            ids = matching["ids"]
            metadatas = matching["metadatas"]
            updated_metadatas = []
            for meta in metadatas:
                new_meta = dict(meta) if meta else {}
                new_meta["status"] = doc_status
                updated_metadatas.append(new_meta)
            col.update(ids=ids, metadatas=updated_metadatas)
    except Exception as e:
        print(f"Error updating Chroma status for {document_id}:", e)


def sync_chroma_knowledge_status(knowledge_id: str, new_status: str):
    """Updates metadata status in ChromaDB approved_hr_knowledge for a specific knowledge_id."""
    try:
        k_col = client.get_or_create_collection(name="approved_hr_knowledge")
        matching = k_col.get(where={"knowledge_id": knowledge_id})
        if matching and matching.get("ids"):
            ids = matching["ids"]
            metadatas = matching["metadatas"]
            updated_metadatas = []
            for meta in metadatas:
                new_meta = dict(meta) if meta else {}
                new_meta["status"] = new_status
                updated_metadatas.append(new_meta)
            k_col.update(ids=ids, metadatas=updated_metadatas)
    except Exception as e:
        print(f"Error updating Chroma knowledge status for {knowledge_id}:", e)


def embed_and_index_knowledge(item: Dict[str, Any]):
    """Embeds question + answer and indexes it in approved_hr_knowledge collection."""
    try:
        k_col = client.get_or_create_collection(name="approved_hr_knowledge")
        knowledge_id = item["knowledge_id"]
        embed_text = f"Question: {item['question']}\nAnswer: {item['answer']}"
        embedding = embedding_model.encode([embed_text])[0]

        metadata = {
            "knowledge_id": knowledge_id,
            "status": item.get("status", "approved"),
            "knowledge_type": item.get("knowledge_type", "general_policy"),
            "source_request_id": item.get("source_request_id") or "",
            "source_document_id": item.get("source_document_id") or "",
            "source_document_version": item.get("source_document_version") or 0,
            "created_by_hr_id": item.get("created_by_hr_id", ""),
            "created_at": item.get("created_at", ""),
        }

        # Check if already exists in ChromaDB collection
        existing = k_col.get(ids=[knowledge_id])
        if existing and existing.get("ids"):
            k_col.update(
                ids=[knowledge_id],
                documents=[embed_text],
                embeddings=[embedding.tolist()],
                metadatas=[metadata],
            )
        else:
            k_col.add(
                ids=[knowledge_id],
                documents=[embed_text],
                embeddings=[embedding.tolist()],
                metadatas=[metadata],
            )
    except Exception as e:
        print(f"Error indexing knowledge {item.get('knowledge_id')}:", e)


def distance_to_similarity(distance: float) -> float:
    """Converts Chroma distance to a normalized similarity score in [0.0, 1.0]."""
    return max(0.0, min(1.0, round(1.0 - (distance / 2.0), 4)))


# ============================================================
# PUBLIC / HEALTH ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "HR RAG Chatbot Backend Running with Ask HR Ticketing & Service Recovery"
    }


# ============================================================
# AUTHENTICATION ENDPOINTS
# ============================================================

@app.post("/login")
def login(request: LoginRequest):
    """Authenticates a user and returns a signed JWT access token."""
    user = auth.get_user_by_username(request.username)
    if not user or not auth.verify_password(request.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = auth.create_access_token(
        data={
            "sub": user["id"],
            "username": user["username"],
            "role": user["role"]
        }
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "role": user["role"],
            "created_at": user["created_at"]
        }
    }


@app.get("/me")
def get_me(current_user: dict = Depends(auth.get_current_user)):
    """Returns profile information for the currently authenticated user."""
    return {"user": current_user}


# ============================================================
# DOCUMENT MANAGEMENT APIS (PROTECTED: HR ONLY)
# ============================================================

@app.get("/documents")
def list_documents(current_user: dict = Depends(auth.require_hr)):
    """Retrieves list of all registered policy documents (HR Role Required)."""
    docs = document_registry.get_all_documents()
    return {
        "documents": docs
    }


@app.delete("/documents/{document_id}")
def deactivate_document(
    document_id: str,
    current_user: dict = Depends(auth.require_hr)
):
    """Marks a document as inactive and cascades pending_review to linked HR knowledge (HR Role Required)."""
    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    updated = document_registry.set_document_status(document_id, "inactive")
    sync_chroma_document_status(document_id, "inactive")

    # Cascade to linked HR-approved knowledge items
    affected_know_ids = hr_knowledge.mark_knowledge_pending_review_by_doc_id(document_id)
    for k_id in affected_know_ids:
        sync_chroma_knowledge_status(k_id, "pending_review")

    return {
        "message": f"Document '{doc['document_name']}' (ID: {document_id}) deactivated.",
        "document": updated,
        "affected_knowledge_ids": affected_know_ids
    }


@app.post("/documents/{document_id}/activate")
def activate_document(
    document_id: str,
    current_user: dict = Depends(auth.require_hr)
):
    """Re-activates a previously deactivated document (HR Role Required)."""
    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    updated = document_registry.set_document_status(document_id, "active")
    sync_chroma_document_status(document_id, "active")

    return {
        "message": f"Document '{doc['document_name']}' (ID: {document_id}) activated.",
        "document": updated
    }


# ============================================================
# UPLOAD PDF (PROTECTED: HR ONLY)
# ============================================================

@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    replaces_document_id: Optional[str] = Form(None),
    current_user: dict = Depends(auth.require_hr)
):
    """Uploads and indexes a new policy PDF incrementally (HR Role Required)."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    filename = os.path.basename(file.filename)
    uploaded_at = datetime.now(timezone.utc).isoformat()

    # Determine document version and handle replacement
    version = 1
    if replaces_document_id:
        old_doc = document_registry.get_document(replaces_document_id)
        if old_doc:
            version = old_doc.get("version", 1) + 1
            document_registry.set_document_status(replaces_document_id, "inactive")
            sync_chroma_document_status(replaces_document_id, "inactive")
            affected_know = hr_knowledge.mark_knowledge_pending_review_by_doc_id(replaces_document_id)
            for k_id in affected_know:
                sync_chroma_knowledge_status(k_id, "pending_review")
    else:
        existing_active = document_registry.find_active_documents_by_name(filename)
        if existing_active:
            highest_version = max(d["version"] for d in existing_active)
            version = highest_version + 1
            for prev_doc in existing_active:
                prev_id = prev_doc["document_id"]
                document_registry.set_document_status(prev_id, "inactive")
                sync_chroma_document_status(prev_id, "inactive")
                affected_know = hr_knowledge.mark_knowledge_pending_review_by_doc_id(prev_id)
                for k_id in affected_know:
                    sync_chroma_knowledge_status(k_id, "pending_review")

    # Save uploaded file
    saved_file_path = os.path.join(DOCUMENTS_DIR, f"{doc_id}_{filename}")
    with open(saved_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract text from PDF
    loader = PyPDFLoader(saved_file_path)
    documents = loader.load()

    # Split into chunks (chunk_size=300, chunk_overlap=50)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        if os.path.exists(saved_file_path):
            os.remove(saved_file_path)
        raise HTTPException(status_code=400, detail="No readable text found in PDF.")

    texts = [chunk.page_content for chunk in chunks]

    # Create embeddings ONLY for the newly uploaded document chunks
    embeddings = embedding_model.encode(texts)

    # Build unique chunk IDs and metadata
    chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = []
    for i, chunk in enumerate(chunks):
        page_number = chunk.metadata.get("page", 0)
        metadatas.append({
            "document_id": doc_id,
            "document_name": filename,
            "page": page_number + 1,
            "version": version,
            "uploaded_at": uploaded_at,
            "status": "active",
            "source": filename
        })

    # Add new chunks to ChromaDB collection
    col = client.get_or_create_collection(name="pdf_data")
    col.add(
        ids=chunk_ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    # Register document in metadata registry
    doc_record = document_registry.register_document(
        document_id=doc_id,
        document_name=filename,
        version=version,
        number_of_chunks=len(chunks),
        file_path=saved_file_path,
        status="active",
        uploaded_at=uploaded_at
    )

    print()
    print("=" * 60)
    print(f"PDF UPLOADED (BY HR: {current_user['username']})")
    print("=" * 60)
    print(f"Document ID: {doc_id}")
    print(f"File: {filename} (v{version})")
    print(f"Pages: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print("=" * 60)
    print()

    return {
        "message": f"'{filename}' (v{version}) uploaded and indexed successfully!",
        "document": doc_record,
        "chunks": len(chunks)
    }


# ============================================================
# QUERY REWRITING (USER ISOLATED)
# ============================================================

def rewrite_query(question: str, user_id: str) -> str:
    user_history = get_user_history(user_id)
    if not user_history:
        return question

    history_text = ""
    for item in user_history[-MAX_HISTORY:]:
        history_text += (
            f"User: {item['question']}\n"
            f"Assistant: {item['answer']}\n\n"
        )

    prompt = f"""
You are a query rewriting component for an HR policy RAG system.

Your job is NOT to answer the question.

Rewrite the user's latest question into a clear,
standalone search query for retrieving information
from an HR policy document.

Use the conversation history to understand references
such as:

- it
- its
- they
- them
- that
- this
- what about
- how about
- and similar follow-up phrases

Keep all important details from the conversation.

Do not invent facts.

If the latest question is already clear and standalone,
return it with minimal changes.

Conversation history:
{history_text}

Latest user question:
{question}

Return ONLY the rewritten search query.
"""

    try:
        response = gemini.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        rewritten = response.text.strip()
        if rewritten:
            return rewritten
    except Exception as e:
        print("Query rewrite error:", e)

    return question


# ============================================================
# GEMINI "ANSWER NOT FOUND" DETECTOR
# ============================================================

# Phrases Gemini uses when the retrieved context does not contain the answer.
# Kept small and discriminative — not a fragile exhaustive list.
_NO_ANSWER_PHRASES = (
    "could not be found in the provided context",
    "cannot be found in the provided context",
    "not found in the provided context",
    "not present in the provided context",
    "not available in the provided context",
    "no information about this in the",
    "the context does not contain",
    "the provided context does not",
    "no mention of",
    "does not appear in the provided",
    "could not find",
    "cannot find this information",
    "information is not available in the context",
    "not included in the provided",
)


def _gemini_says_no_answer(text: str) -> bool:
    """
    Returns True if Gemini's response explicitly states that the answer
    was not found in the provided context.

    Uses a small, stable set of discriminative phrases that Gemini reliably
    produces when instructed not to invent information and the context is empty
    or irrelevant. Does NOT call Gemini a second time.
    """
    lower = text.lower()
    return any(phrase in lower for phrase in _NO_ANSWER_PHRASES)


# ============================================================
# GEMINI ANSWER GENERATION WITH QUOTA/RETRY HANDLING
# ============================================================

def generate_answer(question: str, search_query: str, context: str, user_id: str) -> Tuple[str, bool]:
    """Generates grounded answer using Gemini with Policy vs HR Knowledge hierarchy. Returns (answer_text, success_boolean)."""
    user_history = get_user_history(user_id)
    history_text = ""
    for item in user_history[-MAX_HISTORY:]:
        history_text += (
            f"User: {item['question']}\n"
            f"Assistant: {item['answer']}\n\n"
        )

    prompt = f"""
You are an HR policy assistant.

Answer the employee's question using ONLY the
official HR policy and HR-approved knowledge context provided below.

You may use the conversation history only to understand
what the employee is referring to.

IMPORTANT RULES & PRIORITY:

1. Official policy documents represent the primary authority when they directly answer the question.
2. HR-approved knowledge provides official supplemental answers for questions not directly detailed in the uploaded policy PDFs.
3. If there is an apparent direct contradiction between an official policy document and HR-approved knowledge, prioritize the official active policy document.
4. Do not invent or assume policy information. If the answer cannot be found in the provided context, clearly state that the information could not be found.
5. For situational questions, apply all relevant conditions mentioned in the context.
6. Keep the answer clear, professional, and practical.
7. Mention whether the answer is based on the official policy document (with page number) or HR-approved knowledge.
8. Never expose private employee identities, ticket IDs, or internal confidential discussions.
9. Do not mention "retrieval", "embeddings", "vector database", or technical implementation details to the employee.

Conversation history:
{history_text}

Current employee question:
{question}

Search query used:
{search_query}

Retrieved context:
{context}

Now answer the employee's question.
"""

    for attempt in range(3):
        try:
            response = gemini.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            return response.text.strip(), True
        except Exception as e:
            err_str = str(e)
            print(f"Gemini answer error (attempt {attempt + 1}/3):", e)

            # Fail fast on 429 quota exhaustion (do not waste retries)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota exceeded" in err_str:
                print("Quota exceeded: failing fast without further retries.")
                return "The AI service is temporarily at capacity. Please try again shortly.", False

            if attempt < 2:
                time.sleep(2)

    return "The AI service is temporarily unavailable. Please try again.", False


# ============================================================
# CHAT (MULTI-SOURCE RETRIEVAL: POLICY + HR-APPROVED KNOWLEDGE)
# ============================================================

@app.post("/chat")
async def chat(
    request: ChatRequest,
    current_user: dict = Depends(auth.get_current_user)
):
    """Processes policy questions searching both active documents and approved HR knowledge."""
    question = request.question.strip()
    if not question:
        return {
            "answer": "Please enter a question.",
            "status": "insufficient_context",
            "search_query": "",
            "sources": [],
            "retrieved_context": "",
            "confidence_score": 0.0
        }

    user_id = current_user["id"]

    # Rewrite question using user's specific conversation history
    search_query = rewrite_query(question, user_id=user_id)
    query_embedding = embedding_model.encode(search_query)

    policy_candidates = []
    knowledge_candidates = []
    all_candidates = []

    if RAG_RETRIEVAL_MODE == "hybrid":
        # Phase 7B: Advanced Hybrid Retrieval (Dense Semantic + Okapi BM25 + RRF + Cross-Encoder Reranking)
        hybrid_res = hybrid_retrieval.retrieve_hybrid_candidates(
            question=search_query,
            chroma_client=client,
            embedding_model=embedding_model,
            top_k=5,
            distance_threshold=RAG_MAX_DISTANCE_THRESHOLD
        )
        policy_candidates = hybrid_res["policy_candidates"]
        knowledge_candidates = hybrid_res["knowledge_candidates"]
        all_candidates = hybrid_res["candidates"]

        print()
        print("=" * 60)
        print(f"[HYBRID RAG EVAL] User: {current_user['username']} ({current_user['role']})")
        print(f"Original Question: {question}")
        print(f"Search Query: {search_query}")
        print(f"Dense Policy: {hybrid_res['dense_policy_count']} | BM25 Policy: {hybrid_res['bm25_policy_count']}")
        print(f"Dense Knowledge: {hybrid_res['dense_knowledge_count']} | BM25 Knowledge: {hybrid_res['bm25_knowledge_count']}")
        print(f"Final Policy Candidates: {len(policy_candidates)} | Final Knowledge Candidates: {len(knowledge_candidates)}")
        print("=" * 60)

    else:
        # Phase 7A Baseline: Dense-only semantic retrieval
        p_col = client.get_or_create_collection("pdf_data")
        if p_col.count() > 0:
            try:
                p_results = p_col.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=5,
                    where={"status": "active"},
                    include=["documents", "metadatas", "distances"]
                )
            except Exception as e:
                print("Policy collection query error:", e)
                p_results = p_col.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=5,
                    include=["documents", "metadatas", "distances"]
                )

            p_docs = p_results.get("documents", [[]])[0]
            p_metas = p_results.get("metadatas", [[]])[0]
            p_dists = p_results.get("distances", [[]])[0]

            for i in range(len(p_docs)):
                meta = p_metas[i] if i < len(p_metas) else {}
                dist = p_dists[i] if i < len(p_dists) else 999.0
                if meta.get("status") == "inactive":
                    continue

                sim = distance_to_similarity(dist)
                if dist <= RAG_MAX_DISTANCE_THRESHOLD:
                    policy_candidates.append({
                        "text": p_docs[i],
                        "metadata": meta,
                        "distance": dist,
                        "similarity": sim,
                        "type": "policy"
                    })

        k_col = client.get_or_create_collection("approved_hr_knowledge")
        if k_col.count() > 0:
            try:
                k_results = k_col.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=3,
                    where={"status": "approved"},
                    include=["documents", "metadatas", "distances"]
                )
            except Exception as e:
                print("Knowledge collection query error:", e)
                k_results = k_col.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=3,
                    include=["documents", "metadatas", "distances"]
                )

            k_docs = k_results.get("documents", [[]])[0]
            k_metas = k_results.get("metadatas", [[]])[0]
            k_dists = k_results.get("distances", [[]])[0]

            for i in range(len(k_docs)):
                meta = k_metas[i] if i < len(k_metas) else {}
                dist = k_dists[i] if i < len(k_dists) else 999.0
                if meta.get("status") != "approved":
                    continue

                if meta.get("knowledge_type") not in ("general_policy", "general_hr_information"):
                    continue

                sim = distance_to_similarity(dist)
                if dist <= RAG_MAX_DISTANCE_THRESHOLD:
                    knowledge_candidates.append({
                        "text": k_docs[i],
                        "metadata": meta,
                        "distance": dist,
                        "similarity": sim,
                        "type": "hr_knowledge"
                    })

        all_candidates = policy_candidates + knowledge_candidates

        print()
        print("=" * 60)
        print(f"[RAG EVAL] User: {current_user['username']} ({current_user['role']})")
        print(f"Original Question: {question}")
        print(f"Search Query: {search_query}")
        print(f"Policy Candidates: {len(policy_candidates)} | HR Knowledge Candidates: {len(knowledge_candidates)}")
        print("=" * 60)

    # CASE A: Insufficient context -> Offer Ask HR
    if not all_candidates:
        best_dist = 999.0
        if p_col.count() > 0 and 'p_dists' in locals() and p_dists:
            best_dist = min(best_dist, p_dists[0])
        if k_col.count() > 0 and 'k_dists' in locals() and k_dists:
            best_dist = min(best_dist, k_dists[0])
        best_sim = distance_to_similarity(best_dist) if best_dist < 900 else 0.0

        insufficient_msg = "I couldn't find sufficient information about this in the available HR policy documents or approved HR knowledge."
        append_user_history(user_id, question, insufficient_msg)
        print("Decision: INSUFFICIENT CONTEXT")
        print("=" * 60)
        return {
            "answer": insufficient_msg,
            "status": "insufficient_context",
            "search_query": search_query,
            "sources": [],
            "retrieved_context": "",
            "confidence_score": best_sim
        }

    # Build context from valid evidence (Policy prioritized first, followed by HR knowledge)
    context_sections = []
    sources_list = []
    seen_sources = set()

    if policy_candidates:
        policy_texts = []
        for cand in policy_candidates:
            meta = cand["metadata"]
            doc_name = meta.get("document_name") or meta.get("source", "Policy Document")
            page = meta.get("page", 1)
            ver = meta.get("version", 1)
            doc_id = meta.get("document_id", "")

            policy_texts.append(f"Source: {doc_name} (v{ver}) - Page {page}\n{cand['text']}")

            src_key = f"policy_{doc_name}_{page}"
            if src_key not in seen_sources:
                seen_sources.add(src_key)
                sources_list.append({
                    "type": "policy",
                    "document_name": doc_name,
                    "document_id": doc_id,
                    "page": page,
                    "version": ver
                })
        context_sections.append("=== OFFICIAL POLICY DOCUMENTS ===\n" + "\n\n---\n\n".join(policy_texts))

    if knowledge_candidates:
        knowledge_texts = []
        for cand in knowledge_candidates:
            meta = cand["metadata"]
            k_id = meta.get("knowledge_id", "")
            knowledge_texts.append(f"Source: HR Approved Knowledge Base (Item: {k_id})\n{cand['text']}")

            src_key = f"knowledge_{k_id}"
            if src_key not in seen_sources:
                seen_sources.add(src_key)
                # Fetch question from SQLite for clean display without exposing private employee info
                k_item = hr_knowledge.get_knowledge_by_id(k_id)
                k_q = k_item["question"] if k_item else "General HR Knowledge"
                sources_list.append({
                    "type": "hr_knowledge",
                    "knowledge_id": k_id,
                    "title": "HR Approved Knowledge",
                    "question": k_q
                })
        context_sections.append("=== HR-APPROVED REUSABLE KNOWLEDGE ===\n" + "\n\n---\n\n".join(knowledge_texts))

    full_context = "\n\n====================\n\n".join(context_sections)
    best_confidence = max(c["similarity"] for c in all_candidates)

    # Call Gemini
    answer, success = generate_answer(question, search_query, full_context, user_id=user_id)

    # CASE B: Service Unavailable (API failure / quota) -> Do NOT offer Ask HR as a RAG failure
    if not success:
        print("Decision: SERVICE UNAVAILABLE")
        print("=" * 60)
        return {
            "answer": answer,
            "status": "service_unavailable",
            "search_query": search_query,
            "sources": sources_list,
            "retrieved_context": full_context,
            "confidence_score": best_confidence
        }

    # CASE C: Gemini generated text — but did it actually answer?
    # Gemini may explicitly say the information was not found in the context
    # even when context was provided (e.g., wrong chunk retrieved).
    # Detect this and return insufficient_context so the employee sees Ask HR.
    if _gemini_says_no_answer(answer):
        append_user_history(user_id, question, answer)
        print(f"Decision: GEMINI_NO_ANSWER_IN_CONTEXT (Confidence: {best_confidence:.4f})")
        print(f"Answer:\n{answer}")
        print("=" * 60)
        print()
        return {
            "answer": answer,
            "status": "insufficient_context",
            "search_query": search_query,
            "sources": sources_list,
            "retrieved_context": full_context,
            "confidence_score": best_confidence
        }

    # CASE D: Gemini answered successfully with grounded content
    append_user_history(user_id, question, answer)
    print(f"Decision: ANSWERED (Confidence: {best_confidence:.4f})")
    print(f"Answer:\n{answer}")
    print("=" * 60)
    print()

    return {
        "answer": answer,
        "status": "answered",
        "search_query": search_query,
        "sources": sources_list,
        "retrieved_context": full_context,
        "confidence_score": best_confidence
    }


# ============================================================
# RESET CONVERSATION (PROTECTED: AUTHENTICATED USERS)
# ============================================================

@app.post("/reset")
async def reset_conversation(current_user: dict = Depends(auth.get_current_user)):
    """Clears conversation memory for the authenticated user."""
    clear_user_history(current_user["id"])
    return {
        "message": f"Conversation memory cleared for user '{current_user['username']}'."
    }


# ============================================================
# HR REQUESTS / ASK HR APIS (PHASE 4 & 5)
# ============================================================

@app.post("/hr-requests")
def create_request(
    request_data: CreateHRTicketRequest,
    current_user: dict = Depends(auth.require_employee)
):
    """Creates an HR support ticket for an employee (Employee Role Required)."""
    question = request_data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    ticket = hr_requests.create_hr_request(
        employee_id=current_user["id"],
        employee_username=current_user["username"],
        question=question,
        search_query=request_data.search_query,
        retrieved_context=request_data.retrieved_context,
        sources=request_data.sources,
    )

    # Phase 6: Resilient, non-blocking email notification to HR
    try:
        email_service.notify_hr_new_request(
            request_id=ticket["request_id"],
            employee_username=current_user["username"],
            question=question,
            created_at=ticket["created_at"],
        )
    except Exception as email_err:
        print(f"[Email Notification Error] Failed to send HR notification: {email_err}")

    print()
    print("=" * 60)
    print(f"NEW HR REQUEST CREATED: {ticket['request_id']}")
    print(f"Employee: {current_user['username']} ({current_user['id']})")
    print(f"Question: {question}")
    print("=" * 60)
    print()

    return {
        "message": f"HR request '{ticket['request_id']}' created successfully.",
        "request": ticket
    }


@app.get("/hr-requests")
def list_hr_requests(
    status_filter: Optional[str] = None,
    current_user: dict = Depends(auth.get_current_user)
):
    """Retrieves HR requests: Employees see only their own tickets; HR sees the entire queue."""
    if current_user["role"] == "Employee":
        tickets = hr_requests.get_requests_for_employee(current_user["id"])
    elif current_user["role"] == "HR":
        tickets = hr_requests.get_all_hr_requests(status_filter=status_filter)
    else:
        raise HTTPException(status_code=403, detail="Unauthorized role.")

    return {
        "requests": tickets
    }


@app.get("/hr-requests/{request_id}")
def get_hr_request_detail(
    request_id: str,
    current_user: dict = Depends(auth.get_current_user)
):
    """Retrieves details of a specific request with role-based access restrictions."""
    ticket = hr_requests.get_request_by_id(request_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="HR request not found.")

    # Privacy enforcement: Employee cannot access other employees' requests
    if current_user["role"] == "Employee" and ticket["employee_id"] != current_user["id"]:
        raise HTTPException(status_code=404, detail="HR request not found.")

    return {
        "request": ticket
    }


@app.post("/hr-requests/{request_id}/respond")
def respond_to_hr_request(
    request_id: str,
    respond_data: HRRespondTicketRequest,
    current_user: dict = Depends(auth.require_hr)
):
    """Submits an HR response, optionally approves it as reusable HR knowledge (HR Role Required)."""
    response_text = respond_data.response.strip()
    if not response_text:
        raise HTTPException(status_code=400, detail="Response text cannot be empty.")

    ticket = hr_requests.get_request_by_id(request_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="HR request not found.")

    updated_ticket = hr_requests.respond_to_request(
        request_id=request_id,
        response_text=response_text,
        new_status=respond_data.status or "Resolved",
    )

    created_knowledge = None
    if respond_data.save_as_knowledge:
        # Determine any source document linkage from ticket sources
        src_doc_id = None
        src_doc_ver = None
        if ticket.get("sources"):
            for s in ticket["sources"]:
                if isinstance(s, dict) and s.get("document_id"):
                    src_doc_id = s.get("document_id")
                    src_doc_ver = s.get("version")
                    break

        created_knowledge = hr_knowledge.create_knowledge_item(
            question=ticket["question"],
            answer=response_text,
            created_by_hr_id=current_user["id"],
            created_by_username=current_user["username"],
            source_request_id=request_id,
            source_document_id=src_doc_id,
            source_document_version=src_doc_ver,
            status="approved",
            knowledge_type=respond_data.knowledge_type or "general_policy",
        )
        embed_and_index_knowledge(created_knowledge)

    # Phase 6: Resilient, non-blocking email notification to Employee
    try:
        emp_user = auth.get_user_by_id(ticket["employee_id"])
        emp_email = emp_user["username"] if emp_user else ticket.get("employee_username", "")
        if emp_email and "@" not in emp_email:
            emp_email = f"{emp_email}@company.com"

        if emp_email:
            email_service.notify_employee_request_resolved(
                request_id=request_id,
                employee_email=emp_email,
                question=ticket["question"],
                hr_response=response_text,
                status=updated_ticket.get("status", "Resolved"),
                resolved_at=updated_ticket.get("resolved_at"),
            )
    except Exception as email_err:
        print(f"[Email Notification Error] Failed to send Employee resolution notification: {email_err}")

    print()
    print("=" * 60)
    print(f"HR RESPONDED TO REQUEST: {request_id}")
    print(f"HR User: {current_user['username']}")
    print(f"Status: {updated_ticket['status']}")
    print(f"Saved as Reusable Knowledge: {bool(created_knowledge)}")
    print(f"Response: {response_text}")
    print("=" * 60)
    print()

    return {
        "message": f"Response submitted for request '{request_id}'.",
        "request": updated_ticket,
        "knowledge": created_knowledge
    }


# ============================================================
# HR KNOWLEDGE MANAGEMENT APIS (PROTECTED: HR ONLY)
# ============================================================

@app.post("/hr-knowledge")
def create_hr_knowledge_entry(
    data: CreateHRKnowledgeRequest,
    current_user: dict = Depends(auth.require_hr)
):
    """Creates a new approved HR knowledge item with duplicate check (HR Role Required)."""
    question = data.question.strip()
    answer = data.answer.strip()
    if not question or not answer:
        raise HTTPException(status_code=400, detail="Question and answer cannot be empty.")

    # Check for near-identical duplicate in ChromaDB approved_hr_knowledge
    k_col = client.get_or_create_collection("approved_hr_knowledge")
    if k_col.count() > 0:
        query_emb = embedding_model.encode(question)
        dup_results = k_col.query(
            query_embeddings=[query_emb.tolist()],
            n_results=1,
            where={"status": "approved"}
        )
        if dup_results and dup_results.get("distances") and dup_results["distances"][0]:
            closest_dist = dup_results["distances"][0][0]
            if closest_dist < 0.10:  # Very high semantic similarity
                existing_meta = dup_results["metadatas"][0][0]
                existing_id = existing_meta.get("knowledge_id")
                return {
                    "message": "Similar HR knowledge item already exists.",
                    "warning": "duplicate_detected",
                    "existing_knowledge_id": existing_id,
                    "knowledge": hr_knowledge.get_knowledge_by_id(existing_id)
                }

    item = hr_knowledge.create_knowledge_item(
        question=question,
        answer=answer,
        created_by_hr_id=current_user["id"],
        created_by_username=current_user["username"],
        source_request_id=data.source_request_id,
        source_document_id=data.source_document_id,
        source_document_version=data.source_document_version,
        status=data.status or "approved",
        knowledge_type=data.knowledge_type or "general_policy",
    )

    if item["status"] == "approved":
        embed_and_index_knowledge(item)

    return {
        "message": f"HR knowledge '{item['knowledge_id']}' created successfully.",
        "knowledge": item
    }


@app.get("/hr-knowledge")
def list_hr_knowledge(
    status_filter: Optional[str] = None,
    current_user: dict = Depends(auth.require_hr)
):
    """Retrieves all HR knowledge base items (HR Role Required)."""
    items = hr_knowledge.get_all_knowledge(status_filter=status_filter)
    return {
        "knowledge": items
    }


@app.get("/hr-knowledge/{knowledge_id}")
def get_hr_knowledge_detail(
    knowledge_id: str,
    current_user: dict = Depends(auth.require_hr)
):
    """Retrieves a specific HR knowledge item (HR Role Required)."""
    item = hr_knowledge.get_knowledge_by_id(knowledge_id)
    if not item:
        raise HTTPException(status_code=404, detail="HR knowledge item not found.")
    return {
        "knowledge": item
    }


@app.delete("/hr-knowledge/{knowledge_id}")
def deactivate_hr_knowledge(
    knowledge_id: str,
    current_user: dict = Depends(auth.require_hr)
):
    """Soft deactivates an HR knowledge item so it no longer participates in retrieval (HR Role Required)."""
    item = hr_knowledge.get_knowledge_by_id(knowledge_id)
    if not item:
        raise HTTPException(status_code=404, detail="HR knowledge item not found.")

    updated = hr_knowledge.set_knowledge_status(knowledge_id, "inactive")
    sync_chroma_knowledge_status(knowledge_id, "inactive")

    return {
        "message": f"HR knowledge item '{knowledge_id}' deactivated.",
        "knowledge": updated
    }


@app.post("/hr-knowledge/{knowledge_id}/activate")
def activate_hr_knowledge(
    knowledge_id: str,
    current_user: dict = Depends(auth.require_hr)
):
    """Re-activates a previously deactivated HR knowledge item (HR Role Required)."""
    item = hr_knowledge.get_knowledge_by_id(knowledge_id)
    if not item:
        raise HTTPException(status_code=404, detail="HR knowledge item not found.")

    updated = hr_knowledge.set_knowledge_status(knowledge_id, "approved")
    sync_chroma_knowledge_status(knowledge_id, "approved")

    return {
        "message": f"HR knowledge item '{knowledge_id}' activated.",
        "knowledge": updated
    }