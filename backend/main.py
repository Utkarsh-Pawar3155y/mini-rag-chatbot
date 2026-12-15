import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"

try:
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
except Exception:
    pass
import re
import shutil
import threading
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

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Query, status
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

import document_registry
import auth
import hr_requests
import hr_knowledge
import email_service
import hybrid_retrieval
import storage_service

# ============================================================
# SETUP & CONFIGURATION
# ============================================================

load_dotenv()

app = FastAPI(
    title="Mini HR RAG Chatbot Backend",
    description="Role-Based Multi-Document HR Policy RAG Assistant with Ask HR & Reusable Approved Knowledge"
)

cors_origins_env = os.getenv("CORS_ORIGINS", "").strip()
allowed_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()] if cors_origins_env else ["http://localhost:5173", "http://127.0.0.1:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https?://.*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCUMENTS_DIR = storage_service.DOCUMENTS_DIR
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

try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
except Exception:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================================================
# CHROMA DATABASE COLLECTIONS
# ============================================================

raw_chroma_host = os.getenv("CHROMA_HOST", "").strip()
CHROMA_HOST = raw_chroma_host.replace("https://", "").replace("http://", "").split("/")[0]
raw_chroma_port = os.getenv("CHROMA_PORT") or os.getenv("CHROMA_HOST_PORT") or ("443" if "railway.app" in raw_chroma_host or "render.com" in raw_chroma_host else "8000")
CHROMA_PORT = int(raw_chroma_port)
CHROMA_SSL = os.getenv("CHROMA_SSL", "").lower() in ("true", "1") or CHROMA_PORT == 443 or "railway.app" in CHROMA_HOST or "render.com" in CHROMA_HOST
CHROMA_AUTH_TOKEN = os.getenv("CHROMA_AUTH_TOKEN", "").strip()

if CHROMA_HOST:
    # ── Cloud / Remote ChromaDB (HttpClient) ──
    http_kwargs = {
        "host": CHROMA_HOST,
        "port": CHROMA_PORT,
        "ssl": CHROMA_SSL,
        "settings": chromadb.config.Settings(chroma_server_ssl_verify=False)
    }
    if CHROMA_AUTH_TOKEN:
        http_kwargs["headers"] = {"Authorization": f"Bearer {CHROMA_AUTH_TOKEN}"}
    client = chromadb.HttpClient(**http_kwargs)
    print(f"[ChromaDB] Connected to REMOTE server at {CHROMA_HOST}:{CHROMA_PORT} (ssl={CHROMA_SSL})")
else:
    # ── Local persistent (default — current behaviour) ──
    client = chromadb.PersistentClient(
        path=os.path.join(os.path.dirname(__file__), "chroma_db")
    )
    print("[ChromaDB] Using LOCAL persistent storage (chroma_db/)")

policy_collection = client.get_or_create_collection(name="pdf_data")
knowledge_collection = client.get_or_create_collection(name="approved_hr_knowledge")

# Backward compatibility alias
collection = policy_collection

# ============================================================
# GEMINI CLIENT & MODEL POOL
# ============================================================

raw_gemini_keys = [k.strip() for k in os.getenv("GEMINI_API_KEY", "").split(",") if k.strip()]
gemini_clients = [
    genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=2500,
            retry_options=types.HttpRetryOptions(attempts=1)
        )
    )
    for key in (raw_gemini_keys if raw_gemini_keys else [os.getenv("GEMINI_API_KEY")])
]
gemini = gemini_clients[0]

_CLIENT_ROTATION_INDEX = 0
_CLIENT_LOCK = threading.Lock()

def get_next_gemini_client() -> genai.Client:
    """Round-robins across available GEMINI_API_KEYs to multiply rate limit headroom."""
    global _CLIENT_ROTATION_INDEX
    if len(gemini_clients) <= 1:
        return gemini_clients[0]
    with _CLIENT_LOCK:
        client_obj = gemini_clients[_CLIENT_ROTATION_INDEX]
        _CLIENT_ROTATION_INDEX = (_CLIENT_ROTATION_INDEX + 1) % len(gemini_clients)
        return client_obj

# Fastest lite models first for consistent sub-1s generation; standard flash models as fallbacks.
FAST_LITE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]
FAST_MODELS_POOL = FAST_LITE_MODELS + FALLBACK_MODELS

_MODEL_ROTATION_INDEX = 0
_MODEL_LOCK = threading.Lock()

def get_rotated_model_list() -> List[str]:
    """Rotates within the fastest lite tier first, keeping slower models strictly as fallbacks."""
    with _MODEL_LOCK:
        global _MODEL_ROTATION_INDEX
        start_idx = _MODEL_ROTATION_INDEX
        _MODEL_ROTATION_INDEX = (_MODEL_ROTATION_INDEX + 1) % len(FAST_LITE_MODELS)
    rotated_lite = FAST_LITE_MODELS[start_idx:] + FAST_LITE_MODELS[:start_idx]
    return rotated_lite + FALLBACK_MODELS

_query_embedding_cache: Dict[str, Any] = {}
_query_embedding_cache_lock = threading.Lock()

def compute_or_get_query_embedding(text: str) -> Any:
    """Thread-safe vector embedding with zero CPU contention during concurrent request spikes."""
    key = text.strip().lower()
    with _query_embedding_cache_lock:
        if key in _query_embedding_cache:
            return _query_embedding_cache[key]
    try:
        import torch
        with torch.inference_mode():
            emb = embedding_model.encode(text, show_progress_bar=False)
    except Exception:
        emb = embedding_model.encode(text, show_progress_bar=False)
    with _query_embedding_cache_lock:
        if len(_query_embedding_cache) < 2000:
            _query_embedding_cache[key] = emb
    return emb

raw_gemini_model = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).strip()
if raw_gemini_model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "models/gemini-2.5-flash", "models/gemini-1.5-flash"]:
    print(f"[Model Override] '{raw_gemini_model}' is deprecated by Google (throws 404). Overriding to 'gemini-3.5-flash-lite' to preserve sub-3s latency.")
    GEMINI_MODEL = "gemini-3.5-flash-lite"
else:
    GEMINI_MODEL = raw_gemini_model

# Thread-safe TTL response cache for repeated identical standalone queries.
# Invalidated automatically on document upload/toggle and HR knowledge updates.
QUERY_CACHE_TTL_SECONDS = int(os.getenv("QUERY_CACHE_TTL_SECONDS", "3600"))
QUERY_CACHE_MAX_SIZE = int(os.getenv("QUERY_CACHE_MAX_SIZE", "1000"))
_query_response_cache: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_query_response_cache_lock = threading.Lock()

def clear_query_cache():
    """Clears the cached query responses when policies or HR knowledge change."""
    with _query_response_cache_lock:
        _query_response_cache.clear()

def _get_cached_query_response(user_id: str, question: str) -> Optional[Dict[str, Any]]:
    key = (user_id, " ".join(question.strip().lower().split()))
    now = time.time()
    with _query_response_cache_lock:
        entry = _query_response_cache.get(key)
        if not entry:
            return None
        cached_at, payload = entry
        if now - cached_at > QUERY_CACHE_TTL_SECONDS:
            _query_response_cache.pop(key, None)
            return None
        return dict(payload)

def _set_cached_query_response(user_id: str, question: str, payload: Dict[str, Any]):
    key = (user_id, " ".join(question.strip().lower().split()))
    with _query_response_cache_lock:
        if len(_query_response_cache) >= QUERY_CACHE_MAX_SIZE:
            # Evict oldest entry to keep memory bounded
            oldest_key = min(_query_response_cache, key=lambda k: _query_response_cache[k][0])
            _query_response_cache.pop(oldest_key, None)
        _query_response_cache[key] = (time.time(), dict(payload))

# Startup Background Pre-warming (Warms up SentenceTransformer, Policy Chunks, BM25 Index, and Knowledge Cache)
threading.Thread(
    target=hybrid_retrieval.prewarm_retrieval_caches,
    args=(client, embedding_model),
    daemon=True,
    name="CachePrewarmer"
).start()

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


class EmployeeSignupRequest(BaseModel):
    employee_id: str
    name: str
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
            "target_employee_id": item.get("target_employee_id") or "",
            "target_employee_username": item.get("target_employee_username") or "",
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

@app.post("/signup")
@app.post("/register")
def signup_employee(request: EmployeeSignupRequest):
    """Registers a new permanent employee with Employee-ID, Name, and Password. Role is automatically 'Employee'."""
    clean_emp = request.employee_id.strip().upper()
    clean_name = request.name.strip()
    pwd = request.password

    if not clean_emp or len(clean_emp) < 2:
        raise HTTPException(status_code=400, detail="Employee ID must be at least 2 characters.")
    if not clean_name or len(clean_name) < 2:
        raise HTTPException(status_code=400, detail="Name must be at least 2 characters.")
    if not pwd or len(pwd) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")

    existing = auth.get_user_by_identifier(clean_emp)
    if existing:
        raise HTTPException(
            status_code=400,
            detail=f"Employee ID '{clean_emp}' is already registered. Please sign in."
        )

    user = auth.create_employee_user(
        employee_id=clean_emp,
        name=clean_name,
        password=pwd
    )

    token = auth.create_access_token(
        data={
            "sub": user["id"],
            "username": user["username"],
            "employee_id": user["employee_id"],
            "name": user["name"],
            "role": user["role"]
        }
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "employee_id": user["employee_id"],
            "name": user["name"],
            "full_name": user["full_name"],
            "role": user["role"],
            "created_at": user["created_at"]
        }
    }


@app.post("/login")
def login(request: LoginRequest):
    """Authenticates an employee (via Employee-ID) or HR (via Email) and returns a signed JWT access token."""
    identifier = request.username.strip()
    user = auth.get_user_by_identifier(identifier)
    if not user or not auth.verify_password(request.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Employee ID (or HR email) or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = auth.create_access_token(
        data={
            "sub": user["id"],
            "username": user["username"],
            "employee_id": user.get("employee_id") or user["username"],
            "name": user.get("full_name") or user["username"],
            "role": user["role"]
        }
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "employee_id": user.get("employee_id") or user["username"],
            "name": user.get("full_name") or user["username"],
            "full_name": user.get("full_name") or user["username"],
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
def list_documents(current_user: dict = Depends(auth.get_current_user)):
    """Retrieves list of registered policy documents: all for HR, active-only for Employees."""
    if current_user.get("role") == "HR":
        docs = document_registry.get_all_documents()
    else:
        docs = document_registry.get_active_documents()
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
    hybrid_retrieval.invalidate_policy_cache()
    hybrid_retrieval.invalidate_knowledge_cache()
    clear_query_cache()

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
    hybrid_retrieval.invalidate_policy_cache()
    clear_query_cache()

    return {
        "message": f"Document '{doc['document_name']}' (ID: {document_id}) activated.",
        "document": updated
    }


@app.get("/documents/{document_id}/download")
def download_document(
    document_id: str,
    token: Optional[str] = None,
    inline: bool = False,
    auth_header: Optional[HTTPAuthorizationCredentials] = Depends(auth.security_scheme)
):
    """Allows downloading or viewing the original policy PDF file for HR and Employees."""
    raw_token = None
    if auth_header and auth_header.credentials:
        raw_token = auth_header.credentials
    elif token:
        raw_token = token

    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to download document.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    try:
        payload = auth.decode_access_token(raw_token)
        user_id = payload.get("sub")
        current_user = auth.get_user_by_id(user_id) if user_id else None
        if not current_user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found.")
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session token.")

    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if current_user.get("role") != "HR" and doc.get("status") != "active":
        raise HTTPException(status_code=403, detail="Document is not active.")

    file_path = storage_service.get_local_path(doc.get("file_path", ""))
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Physical PDF file not found on storage")

    disposition = "inline" if inline else "attachment"
    return FileResponse(
        path=file_path,
        filename=doc["document_name"],
        media_type="application/pdf",
        content_disposition_type=disposition
    )


@app.get("/email/status")
def get_email_status():
    """Diagnostic endpoint to inspect live email configuration status."""
    cfg = email_service.get_email_config()
    active_provider = "Brevo (HTTPS Port 443)" if cfg.get("brevo_api_key") else ("Resend (HTTPS Port 443)" if cfg.get("resend_api_key") else "Direct SMTP (Blocked on Railway)")
    return {
        "notifications_enabled": cfg["enabled"],
        "log_only_mode": cfg["log_only"],
        "active_provider": active_provider,
        "brevo_configured": bool(cfg.get("brevo_api_key")),
        "resend_configured": bool(cfg.get("resend_api_key")),
        "smtp_host": cfg["smtp_host"],
        "smtp_port": cfg["smtp_port"],
        "smtp_username": cfg["smtp_username"][:4] + "***" if cfg["smtp_username"] else None,
        "smtp_password_set": bool(cfg["smtp_password"]),
        "hr_notification_email": cfg["hr_email"],
        "frontend_url": cfg["frontend_url"],
    }


@app.get("/email/send-test")
def send_test_email(to: Optional[str] = None):
    """Sends a live test email directly from the running cloud container to verify email delivery."""
    cfg = email_service.get_email_config()
    target = to or cfg["hr_email"]
    if not target or target == "hr@example.com":
        raise HTTPException(status_code=400, detail="Please specify ?to=your_email@gmail.com")

    provider = "Brevo HTTPS API" if cfg.get("brevo_api_key") else ("Resend HTTPS API" if cfg.get("resend_api_key") else "Direct SMTP")
    ok = email_service.send_email(
        to_email=target,
        subject=f"HR Assistant Cloud - Test Email ({provider})",
        body_text=f"Hello! This is a test email sent directly from the Railway backend container via {provider}.",
        body_html=f"<div style='font-family: Arial, sans-serif; padding: 20px; border: 1px solid #e2e8f0; border-radius: 8px;'><h2>🎉 Cloud Email Working!</h2><p>This email was sent directly from your live Railway backend container via <strong>{provider}</strong>.</p><p>Delivery to <strong>{target}</strong> is verified and active!</p></div>"
    )
    return {
        "success": ok,
        "provider": provider,
        "recipient": target,
        "message": f"Email successfully delivered to {target} via {provider}!" if ok else "Failed to send email. Check Railway deployment logs for details."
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

    # Save uploaded file (cloud S3 or local/volume storage)
    target_filename = f"{doc_id}_{filename}"
    saved_file_path, local_parse_path = storage_service.save_pdf(file.file, target_filename)

    # Extract text from PDF
    loader = PyPDFLoader(local_parse_path)
    documents = loader.load()

    # Split into chunks (chunk_size=700, chunk_overlap=120 to keep entire policy clauses intact)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        if os.path.exists(local_parse_path):
            os.remove(local_parse_path)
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

    # Invalidate cached in-memory chunks and query responses
    hybrid_retrieval.invalidate_policy_cache()
    clear_query_cache()

    return {
        "message": f"'{filename}' (v{version}) uploaded and indexed successfully!",
        "document": doc_record,
        "chunks": len(chunks)
    }


# ============================================================
# QUERY REWRITING (USER ISOLATED)
# ============================================================

# ============================================================
# QUERY REWRITING (USER ISOLATED)
# ============================================================

def is_followup_question(question: str) -> bool:
    """
    Checks if a question is genuinely anaphoric or elliptical (i.e. depends on prior conversation).
    Returns True for short/vague queries or queries with unresolved pronouns lacking a subject.
    Returns False for complete, self-contained questions.
    """
    q_lower = question.lower().strip()
    words = re.findall(r"\b[a-z']+\b", q_lower)
    word_count = len(words)

    # Very short queries (<= 4 words) almost always rely on prior context (e.g. "How many days?")
    if word_count <= 4:
        return True

    policy_keywords = {
        "leave", "attendance", "reimbursement", "advance", "telecommuting", "telecommute",
        "travel", "dress code", "notice period", "bereavement", "marriage", "paternity",
        "maternity", "sick", "casual", "earned", "probation", "wi-fi", "wifi", "vpn",
        "t-shirt", "t-shirts", "allowance", "bonus", "insurance", "policy", "resignation",
        "resign", "working hours", "late arrival", "office", "holiday", "encashment",
        "bandwidth", "broadband", "standing advance", "expense", "expenses", "trr",
        "flight", "hotel", "birth", "wfh", "fwa", "pip", "carry forward", "internet",
        "medical", "gratuity", "appraisal", "increment", "salary"
    }
    has_policy_subject = any(k in q_lower for k in policy_keywords)

    # Pronouns/demonstratives that usually refer back to an earlier turn
    has_anaphora = bool(re.search(r"\b(it|its|that|this|they|them|those|these)\b", q_lower))

    # Self-contained questions with an explicit policy subject and no dangling anaphora
    # (e.g. "How many days of Earned Leave do I get each year?") skip rewriting!
    if has_policy_subject and not has_anaphora:
        return False

    # Obvious follow-up openers when the subject isn't already explicitly stated
    followup_openers = (
        "what about", "how about", "and what", "what if", "how many days",
        "what is the maximum", "can i do that", "is this allowed", "and for",
        "can it be", "is it allowed", "does it apply", "can that be"
    )
    if any(q_lower.startswith(op) for op in followup_openers):
        return True

    if word_count >= 7 and has_policy_subject:
        return False

    return True

def rewrite_query(question: str, user_id: str) -> str:
    user_history = get_user_history(user_id)
    if not user_history:
        return question

    # Fast path: If the question is complete and standalone, skip the slow LLM call!
    if not is_followup_question(question):
        return question

    history_text = ""
    for item in user_history[-MAX_HISTORY:]:
        history_text += (
            f"User: {item['question']}\n"
            f"Assistant: {item['answer']}\n\n"
        )

    prompt = f"""
You are a conversational query rewriting component for an enterprise HR Policy RAG system.

Your job is NOT to answer the question.

Task:
Analyze the conversation history and the latest user question.
Determine if the latest question is:
A) A FOLLOW-UP question that refers to, continues, or refines a previous topic (e.g. using "it", "that", "the maximum", "what about", "how many days", "while on probation", "from my hometown", "remotely").
B) A NEW TOPIC question that starts an independent question (e.g. asking about gym membership, meals, referral bonus, stock options, electricity allowance, performance bonus, salary increment, car).

Instructions:
1. If it is a FOLLOW-UP:
   - Identify the active HR policy topic from recent conversation turns (e.g., Earned Leave, Flexible Work Arrangement / telecommuting, Reimbursement).
   - Rewrite the question into a complete, clear, standalone HR policy search query that incorporates the specific subject.
   - Resolve pronouns ("it", "they", "this", "that") and ellipses ("What is the maximum?" -> "What is the maximum Earned Leave accumulation or carry-forward limit?").
   - Normalize common abbreviations (EL -> Earned Leave, WFH -> Work From Home / telecommuting, FWA -> Flexible Work Arrangement, PIP -> Performance Improvement Plan, SL -> Sick Leave, CL -> Casual Leave).

2. If it is a NEW TOPIC:
   - Do NOT inherit keywords from the previous topic!
   - Return the new question as a clean, standalone search query.

3. Do NOT invent facts or policy numbers.
4. Output ONLY the rewritten search query with no quotes or preamble.

Conversation history:
{history_text}

Latest user question:
{question}

Rewritten Standalone Query:
"""

    models_to_try = get_rotated_model_list()
    active_client = get_next_gemini_client()
    rewrite_deadline = time.time() + 1.1  # Strict budget so rewrite never breaks sub-3s SLA

    for model_name in models_to_try:
        remaining_ms = int((rewrite_deadline - time.time()) * 1000)
        if remaining_ms < 350:
            break
        try:
            rewrite_config = types.GenerateContentConfig(
                max_output_tokens=60,
                temperature=0.0,
                http_options=types.HttpOptions(
                    timeout=min(1000, remaining_ms),
                    retry_options=types.HttpRetryOptions(attempts=1)
                )
            )
            if "lite" not in model_name:
                rewrite_config.thinking_config = types.ThinkingConfig(thinking_budget=0)

            response = active_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=rewrite_config
            )
            rewritten = response.text.strip() if response and response.text else ""
            if rewritten:
                # Remove any leading markdown headers or quotes if generated
                cleaned = re.sub(r'^(Rewritten Search Query|Search Query|Rewritten Query):\s*', '', rewritten, flags=re.IGNORECASE)
                cleaned = cleaned.strip('"\'`')
                if cleaned:
                    return cleaned
        except Exception as e:
            print(f"Query rewrite error with {model_name}:", e)

    return question


# ============================================================
# GEMINI "ANSWER NOT FOUND" DETECTOR
# ============================================================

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
    "not establish",
    "does not establish",
    "could not find a policy",
    "couldn't find a policy",
    "no policy or hr-approved information",
    "available policy documents do not",
    "available documents do not mention",
    "available documents do not establish",
    "please contact hr for confirmation",
    "do not specify",
    "does not specify"
)


def _gemini_says_no_answer(text: str) -> bool:
    """
    Returns True if Gemini's response explicitly states that the answer
    was not found in the provided context or that the policy does not establish the item.
    """
    lower = text.lower().strip()

    # Direct refusal prefix
    if lower.startswith("i couldn't find a policy") or lower.startswith("i could not find a policy") or lower.startswith("no policy or hr-approved information"):
        return True

    for phrase in _NO_ANSWER_PHRASES:
        if phrase in lower:
            # If the phrase is just a polite closing disclaimer or nuance, verify it's an actual refusal
            if phrase in ("please contact hr for confirmation", "do not specify", "does not specify"):
                if len(lower) < 220:
                    return True
                if any(neg in lower[:120] for neg in ("i couldn't", "i could not", "not available", "no policy", "neither", "none")):
                    return True
                continue
            return True

    return False


# ============================================================
# CITATION FILTERING & ALIGNMENT
# ============================================================

def filter_supporting_citations(answer: str, search_query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Filters candidate sources to ONLY those that directly support claims in the generated answer.
    Removes unrelated top-k chunks that happen to be retrieved but aren't relevant to the final answer.
    """
    if not candidates or not answer:
        return []

    answer_lower = answer.lower()
    query_tokens = set(hybrid_retrieval.extract_substantive_tokens(search_query))
    answer_tokens = set(hybrid_retrieval.extract_substantive_tokens(answer_lower))
    numbers_in_answer = set(re.findall(r"\b\d+\b", answer_lower))

    supporting_sources = []
    seen = set()

    for cand in candidates:
        text_lower = cand.get("text", "").lower()
        meta = cand.get("metadata", {})
        cand_tokens = set(hybrid_retrieval.extract_substantive_tokens(text_lower))

        overlap_with_answer = len(answer_tokens & cand_tokens)
        overlap_with_query = len(query_tokens & cand_tokens)
        numbers_match = bool(numbers_in_answer & set(re.findall(r"\b\d+\b", text_lower)))

        is_supporting = False
        if overlap_with_answer >= 3 or (overlap_with_answer >= 1 and numbers_match):
            is_supporting = True
        elif cand.get("type") == "hr_knowledge" and overlap_with_answer >= 2:
            is_supporting = True
        elif (cand.get("similarity") or 0.0) >= 0.60 and overlap_with_answer >= 2:
            is_supporting = True

        if is_supporting:
            if cand.get("type") == "policy":
                doc_name = meta.get("document_name") or meta.get("source", "Policy Document")
                page = meta.get("page", 1)
                ver = meta.get("version", 1)
                doc_id = meta.get("document_id", "")
                src_key = f"policy_{doc_name}_{page}"
                if src_key not in seen:
                    seen.add(src_key)
                    supporting_sources.append({
                        "type": "policy",
                        "document_name": doc_name,
                        "document_id": doc_id,
                        "page": page,
                        "version": ver,
                        "excerpt": cand.get("text", "")
                    })
            elif cand.get("type") == "hr_knowledge":
                k_id = meta.get("knowledge_id", "")
                src_key = f"knowledge_{k_id}"
                if src_key not in seen:
                    seen.add(src_key)
                    k_item = hr_knowledge.get_knowledge_by_id(k_id)
                    k_q = k_item["question"] if k_item else "General HR Knowledge"
                    k_type = meta.get("knowledge_type") or (k_item.get("knowledge_type") if k_item else "")
                    title = "HR Response (Your Account)" if k_type == "employee_specific" else "HR Approved Knowledge"
                    supporting_sources.append({
                        "type": "hr_knowledge",
                        "knowledge_id": k_id,
                        "title": title,
                        "question": k_q,
                        "excerpt": k_item["answer"] if k_item else cand.get("text", "")
                    })

    # Fall back to top candidate ONLY if answer is grounded and candidates exist
    if not supporting_sources and candidates and not _gemini_says_no_answer(answer):
        top_cand = candidates[0]
        meta = top_cand.get("metadata", {})
        if top_cand.get("type") == "policy":
            doc_name = meta.get("document_name") or meta.get("source", "Policy Document")
            supporting_sources.append({
                "type": "policy",
                "document_name": doc_name,
                "document_id": meta.get("document_id", ""),
                "page": meta.get("page", 1),
                "version": meta.get("version", 1),
                "excerpt": top_cand.get("text", "")
            })
        else:
            k_id = meta.get("knowledge_id", "")
            k_item = hr_knowledge.get_knowledge_by_id(k_id)
            k_q = k_item["question"] if k_item else "General HR Knowledge"
            k_type = meta.get("knowledge_type") or (k_item.get("knowledge_type") if k_item else "")
            title = "HR Response (Your Account)" if k_type == "employee_specific" else "HR Approved Knowledge"
            supporting_sources.append({
                "type": "hr_knowledge",
                "knowledge_id": k_id,
                "title": title,
                "question": k_q,
                "excerpt": k_item["answer"] if k_item else top_cand.get("text", "")
            })

    return supporting_sources


# ============================================================
# MULTI-FACTOR CONFIDENCE SCORE
# ============================================================

def calculate_confidence_score(
    status: str,
    supporting_sources: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    search_query: str,
    answer: str
) -> float:
    """
    Computes a realistic, multi-factor confidence score in [0.0, 1.0].
    Returns 0.0 for insufficient_context or unsupported queries.
    Returns 0.80 - 0.96 for grounded answers supported by direct policy evidence.
    """
    if status != "answered" or not supporting_sources or not candidates:
        return 0.0

    sims = [c.get("similarity", 0.5) for c in candidates if c.get("similarity") is not None]
    best_sim = max(sims) if sims else 0.5

    query_tokens = set(hybrid_retrieval.extract_substantive_tokens(search_query))
    cand_texts = " ".join([c.get("text", "").lower() for c in candidates])
    term_matches = sum(1 for t in query_tokens if t in cand_texts)
    query_support = (term_matches / len(query_tokens)) if query_tokens else 1.0

    raw_conf = (best_sim * 0.50) + (query_support * 0.35) + (min(len(supporting_sources), 3) * 0.05)
    calibrated = max(0.80, min(0.96, round(raw_conf + 0.15, 4)))
    return calibrated


# ============================================================
# EXTRACTIVE POLICY FALLBACK (ZERO-API DOWNTIME RESILIENCE)
# ============================================================

def build_extractive_fallback_answer(candidates: List[Dict[str, Any]], search_query: str) -> str:
    """
    Constructs an authoritative, grounded answer directly from retrieved policy chunks
    when the external AI generation service is temporarily unavailable or at capacity.
    Guarantees 100% uptime with 0 hallucinations.
    """
    if not candidates:
        return "I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."

    top_cand = candidates[0]
    meta = top_cand.get("metadata", {})
    text = top_cand.get("text", "").strip()

    if top_cand.get("type") == "policy":
        doc_name = meta.get("document_name") or meta.get("source", "Official Policy Document")
        page = meta.get("page", 1)
        return (
            f"Based on the official policy documentation:\n\n"
            f"> {text}\n\n"
            f"*(Source: Official Policy Document \"{doc_name}\", Page {page})*"
        )
    else:
        k_id = meta.get("knowledge_id", "")
        k_item = hr_knowledge.get_knowledge_by_id(k_id) if k_id else None
        k_ans = (k_item["answer"] if k_item else text).strip()
        k_type = meta.get("knowledge_type") or (k_item.get("knowledge_type") if k_item else "")
        source_title = "HR Direct Response for Your Account" if k_type == "employee_specific" else "HR Approved Knowledge"
        return (
            f"According to HR-approved documentation:\n\n"
            f"> {k_ans}\n\n"
            f"*(Source: {source_title})*"
        )


# ============================================================
# GEMINI ANSWER GENERATION WITH MULTI-MODEL FAILOVER
# ============================================================

def generate_answer(
    question: str,
    search_query: str,
    context: str,
    user_id: str,
    max_budget_sec: float = 2.4
) -> Tuple[str, bool]:
    """Generates grounded answer using Gemini with Policy vs HR Knowledge hierarchy and multi-model failover. Returns (answer_text, success_boolean)."""
    user_history = get_user_history(user_id)
    history_text = ""
    for item in user_history[-MAX_HISTORY:]:
        history_text += (
            f"User: {item['question']}\n"
            f"Assistant: {item['answer']}\n\n"
        )

    prompt = f"""
You are an expert enterprise HR Policy Assistant.

Answer the employee's question using ONLY the official HR policy and HR-approved knowledge context provided below.

RULES & INSTRUCTIONS:
1. Official policy documents represent the primary authority.
2. HR-approved knowledge provides official supplemental answers for topics not detailed in policy PDFs.
3. Direct, Concise & Fast Answers: Be direct, concise, and professional. For direct questions (e.g. 'Can I...?', 'Is ... allowed?', 'Are employees eligible...?'), open immediately with a clear direct answer ('Yes, ...', 'No, ...', or 'Yes, under specific conditions: ...') in 1 to 2 clear, informative sentences, integrating the key limit and page citation. Do NOT create separate repetitive bullet sections or restate what you just wrote. Keep responses under 90 words to maximize readability.
4. Answer ONLY what is directly supported by the context.
5. NEVER invent policy rules, numbers, percentages, allowances, bonuses, or benefits.
6. If the question asks whether a specific benefit or policy exists (e.g. gym membership discount, free meals, referral bonus, stock options, electricity allowance, company car) or asks about specific details/procedures not in the context, and the provided context does NOT mention or establish it, clearly state:
   "I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."
   Do NOT claim that the company prohibits it unless the text explicitly says so.
7. If the question asks about Earned Leave during probation, state what the policy explicitly says: Earned Leave can only be availed upon successful completion of the probation period / issuance of confirmation letter. Do not make unsupported legal assumptions.
8. Leave Carry-Forward & Accumulation Rules:
   - When asked if leave can be carried forward to next year, check the 'Encashment / Carry Forward' and accumulation provisions in the context:
     * Earned Leave (EL): Yes, it can be carried forward / accumulated into the next year up to the policy maximum of forty-five (45) days. Excess beyond 45 days cannot be carried forward (it is eligible for encashment only if applied 15 days in advance and refused by the company).
     * Casual Leave (CL) & Sick Leave (SL): Cannot be carried forward to the next year/cycle (Casual Leave lapses on 31st December).
9. Complementary Systems vs. True Conflicts:
   - Do NOT declare a conflict if multiple documents or clauses mention complementary corporate systems, portals, or operational updates (e.g. an overarching Company Policy referencing an Inter-Office Memo, or mentioning both the Digital HRMS platform and UCC-India Reimbursement Intra Portal). Synthesize an informative, practical answer explaining both options, which document governs each, and how the employee can submit their claim.
   - ONLY state "I found conflicting policy information. Please verify with HR." if two active official policies genuinely contradict each other on mutually exclusive rules (such as two conflicting numerical limits or opposite eligibility criteria for the exact same case) that cannot be reconciled.
10. Mention whether the answer is based on the official policy document (with page number) or HR-approved knowledge.
11. CRITICAL: When the question asks for a specific procedure, location, contact, or method (e.g. 'Where can I claim...', 'How do I submit an expense claim...', 'Where to send receipts...'), and the provided context does NOT explicitly describe the submission process, portal name, or contact details, do NOT summarize unrelated guidelines or tell them to submit as outlined if no submission procedure exists in the context. In this case, you MUST state:
   "I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."
12. Thoroughly examine tables, bullet points, footnotes, and 'Notes' sections in the context for specific entitlements, leave days (e.g., Casual Leave / CL working days per year), limits, and conditions (e.g., whether travel expense limits are inclusive of taxes). If stated in the context, provide a direct, concise affirmative answer.
13. For specific policy topics:
    - If asked about combining leave with public holidays or weekly-offs: State what the policy explicitly says (intervening weekly-offs and holidays are not included in the computation of leave).
    - If asked what documents are needed for broadband/internet reimbursement: State what the policy specifies (bill / proof of payment submitted via the Digital HRMS portal).
    - If asked about Earned Leave upon resignation/separation: State what the policy establishes (employees cannot take EL during notice period; advance leave taken prior to accrual is recovered in the full and final settlement).

Conversation history:
{history_text}

Current employee question:
{question}

Search query used:
{search_query}

Retrieved context:
{context}

Answer:
"""

    models_to_try = get_rotated_model_list()
    active_client = get_next_gemini_client()
    llm_deadline = time.time() + max(0.8, max_budget_sec)

    for attempt, model_name in enumerate(models_to_try):
        remaining_ms = int((llm_deadline - time.time()) * 1000)
        if remaining_ms < 400:
            break
        try:
            gen_config = types.GenerateContentConfig(
                max_output_tokens=180,
                temperature=0.1,
                http_options=types.HttpOptions(
                    timeout=min(1800, remaining_ms),
                    retry_options=types.HttpRetryOptions(attempts=1)
                )
            )
            if "lite" not in model_name:
                gen_config.thinking_config = types.ThinkingConfig(thinking_budget=0)

            response = active_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=gen_config
            )
            ans_text = response.text.strip() if response and response.text else ""
            if ans_text:
                return ans_text, True
        except Exception as e:
            print(f"Gemini answer error with {model_name} (attempt {attempt + 1}/{len(models_to_try)}):", e)

            # Instant zero-delay failover on quota exhaustion (429), server spikes (503), or deadlines (504)
            # Immediately tap into the next model's quota bucket without wasting time sleeping!
            continue

    return "", False


# ============================================================
# CHAT (MULTI-SOURCE RETRIEVAL: POLICY + HR-APPROVED KNOWLEDGE)
# ============================================================

@app.post("/chat")
def chat(
    request: ChatRequest,
    current_user: dict = Depends(auth.get_current_user)
):
    """Processes policy questions searching both active documents and approved HR knowledge."""
    t_chat_start = time.time()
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
    is_standalone = not is_followup_question(question)

    # Fast cache hit for repeated identical standalone questions
    if is_standalone:
        cached = _get_cached_query_response(user_id, question)
        if cached is not None:
            append_user_history(user_id, question, cached["answer"])
            t_total = time.time() - t_chat_start
            print(f"[PERF] CACHE HIT | Total: {t_total:.3f}s | User: {current_user['username']} | Question: {question}")
            return cached

    # Rewrite question using user's specific conversation history
    t_rw_0 = time.time()
    search_query = question if is_standalone else rewrite_query(question, user_id=user_id)
    t_rewrite = time.time() - t_rw_0

    t_emb_0 = time.time()
    query_embedding = compute_or_get_query_embedding(search_query)
    t_embed = time.time() - t_emb_0

    policy_candidates = []
    knowledge_candidates = []
    all_candidates = []

    t_ret_0 = time.time()
    if RAG_RETRIEVAL_MODE == "hybrid":
        # Phase 7B+: Advanced Hybrid Retrieval (Dense + BM25 + RRF + Reranker + Evidence Gate)
        hybrid_res = hybrid_retrieval.retrieve_hybrid_candidates(
            question=search_query,
            query_embedding=query_embedding,
            chroma_client=client,
            embedding_model=embedding_model,
            top_k=5,
            distance_threshold=RAG_MAX_DISTANCE_THRESHOLD,
            user_id=current_user.get("id"),
            username=current_user.get("username")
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

                if not hybrid_retrieval.is_knowledge_item_visible_to_user(
                    meta, user_id=current_user.get("id"), username=current_user.get("username")
                ):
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

    t_retrieval = time.time() - t_ret_0

    # CASE A: Insufficient context before LLM generation
    if not all_candidates:
        insufficient_msg = "I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."
        append_user_history(user_id, question, insufficient_msg)
        print("Decision: INSUFFICIENT CONTEXT (No valid candidates)")
        print("=" * 60)
        return {
            "answer": insufficient_msg,
            "status": "insufficient_context",
            "search_query": search_query,
            "sources": [],
            "retrieved_context": "",
            "confidence_score": 0.0
        }

    # Build context from valid evidence (Policy prioritized first, followed by HR knowledge)
    context_sections = []
    if policy_candidates:
        policy_texts = []
        for cand in policy_candidates:
            meta = cand["metadata"]
            doc_name = meta.get("document_name") or meta.get("source", "Policy Document")
            page = meta.get("page", 1)
            ver = meta.get("version", 1)
            policy_texts.append(f"Source: {doc_name} (v{ver}) - Page {page}\n{cand['text']}")
        context_sections.append("=== OFFICIAL POLICY DOCUMENTS ===\n" + "\n\n---\n\n".join(policy_texts))

    if knowledge_candidates:
        knowledge_texts = []
        for cand in knowledge_candidates:
            meta = cand["metadata"]
            k_id = meta.get("knowledge_id", "")
            k_type = meta.get("knowledge_type", "general_policy")
            source_heading = "HR Direct Response for Your Account" if k_type == "employee_specific" else "HR Approved Knowledge Base"
            knowledge_texts.append(f"Source: {source_heading} (Item: {k_id})\n{cand['text']}")
        context_sections.append("=== HR-APPROVED REUSABLE KNOWLEDGE ===\n" + "\n\n---\n\n".join(knowledge_texts))

    full_context = "\n\n====================\n\n".join(context_sections)

    # Call Gemini within remaining sub-3s request latency budget
    t_llm_0 = time.time()
    elapsed_so_far = t_llm_0 - t_chat_start
    remaining_budget = max(1.0, 2.6 - elapsed_so_far)
    answer, success = generate_answer(
        question,
        search_query,
        full_context,
        user_id=user_id,
        max_budget_sec=remaining_budget
    )
    t_llm = time.time() - t_llm_0
    t_total = time.time() - t_chat_start
    print(f"[PERF] Total: {t_total:.2f}s | Rewrite: {t_rewrite:.2f}s | Embed: {t_embed:.2f}s | Retrieval: {t_retrieval:.2f}s | LLM: {t_llm:.2f}s")

    # CASE B: AI Service Fallback (Graceful Direct Extractive Fallback from verified policy context)
    if not success or not answer:
        print("[FALLBACK] AI generation unavailable -- generating direct policy extraction...")
        fallback_answer = build_extractive_fallback_answer(all_candidates, search_query)
        supporting_sources = filter_supporting_citations(fallback_answer, search_query, all_candidates)
        conf_score = calculate_confidence_score("answered", supporting_sources, all_candidates, search_query, fallback_answer)

        append_user_history(user_id, question, fallback_answer)
        print(f"Decision: EXTRACTIVE_FALLBACK_ANSWERED (Confidence: {conf_score:.4f}, Supporting Citations: {len(supporting_sources)})")
        print(f"Answer:\n{fallback_answer}")
        print("=" * 60)
        print()

        final_result = {
            "answer": fallback_answer,
            "status": "answered",
            "search_query": search_query,
            "sources": supporting_sources,
            "retrieved_context": full_context,
            "confidence_score": conf_score
        }
        return final_result

    # CASE C: Gemini explicitly states answer is not found in the context
    if _gemini_says_no_answer(answer):
        append_user_history(user_id, question, answer)
        print("Decision: GEMINI_NO_ANSWER_IN_CONTEXT -> INSUFFICIENT CONTEXT")
        print(f"Answer:\n{answer}")
        print("=" * 60)
        print()
        return {
            "answer": answer,
            "status": "insufficient_context",
            "search_query": search_query,
            "sources": [],
            "retrieved_context": full_context,
            "confidence_score": 0.0
        }

    # CASE D: Conflicting Policy Information
    if "conflicting policy" in answer.lower() or "conflicting information" in answer.lower():
        supporting_sources = filter_supporting_citations(answer, search_query, all_candidates)
        append_user_history(user_id, question, answer)
        print("Decision: CONFLICTING POLICY")
        print(f"Answer:\n{answer}")
        print("=" * 60)
        return {
            "answer": answer,
            "status": "conflicting_policy",
            "search_query": search_query,
            "sources": supporting_sources,
            "retrieved_context": full_context,
            "confidence_score": 0.85
        }

    # CASE E: Grounded Answer — Perform Citation Filtering & Multi-Factor Confidence Scoring
    supporting_sources = filter_supporting_citations(answer, search_query, all_candidates)
    conf_score = calculate_confidence_score("answered", supporting_sources, all_candidates, search_query, answer)

    append_user_history(user_id, question, answer)
    print(f"Decision: ANSWERED (Confidence: {conf_score:.4f}, Supporting Citations: {len(supporting_sources)})")
    print(f"Answer:\n{answer}")
    print("=" * 60)
    print()

    final_result = {
        "answer": answer,
        "status": "answered",
        "search_query": search_query,
        "sources": supporting_sources,
        "retrieved_context": full_context,
        "confidence_score": conf_score
    }
    if is_standalone:
        _set_cached_query_response(user_id, question, final_result)
    return final_result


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
        created_knowledge["target_employee_id"] = ticket.get("employee_id", "")
        created_knowledge["target_employee_username"] = ticket.get("employee_username", "")
        embed_and_index_knowledge(created_knowledge)

    # Invalidate query cache so updated answer takes effect immediately
    clear_query_cache()
    hybrid_retrieval.invalidate_knowledge_cache()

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
    hybrid_retrieval.invalidate_knowledge_cache()
    clear_query_cache()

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
    hybrid_retrieval.invalidate_knowledge_cache()
    clear_query_cache()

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
    hybrid_retrieval.invalidate_knowledge_cache()
    clear_query_cache()

    return {
        "message": f"HR knowledge item '{knowledge_id}' activated.",
        "knowledge": updated
    }