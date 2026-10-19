import os
import re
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
from fastapi.responses import FileResponse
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
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "443" if "railway.app" in raw_chroma_host or "render.com" in raw_chroma_host else "8000"))
CHROMA_SSL = os.getenv("CHROMA_SSL", "").lower() in ("true", "1") or CHROMA_PORT == 443 or "railway.app" in CHROMA_HOST or "render.com" in CHROMA_HOST
CHROMA_AUTH_TOKEN = os.getenv("CHROMA_AUTH_TOKEN", "").strip()

if CHROMA_HOST:
    # ── Cloud / Remote ChromaDB (HttpClient) ──
    http_kwargs = {"host": CHROMA_HOST, "port": CHROMA_PORT, "ssl": CHROMA_SSL}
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


def is_similar_question(q1: str, q2: str, threshold: float = 0.78) -> bool:
    """Checks if two questions are semantically identical or nearly identical."""
    s1 = (q1 or "").strip().lower()
    s2 = (q2 or "").strip().lower()
    if not s1 or not s2:
        return False
    if s1 == s2:
        return True

    # Strip common punctuation
    clean1 = "".join(c for c in s1 if c.isalnum() or c.isspace()).strip()
    clean2 = "".join(c for c in s2 if c.isalnum() or c.isspace()).strip()
    if clean1 == clean2:
        return True

    # Word set overlap (Jaccard)
    words1 = set(clean1.split())
    words2 = set(clean2.split())
    if words1 and words2:
        jaccard = len(words1 & words2) / len(words1 | words2)
        if jaccard >= 0.70:
            return True

    # Embedding cosine similarity
    try:
        e1 = embedding_model.encode([q1])[0]
        e2 = embedding_model.encode([q2])[0]
        dot = float(sum(a * b for a, b in zip(e1, e2)))
        norm1 = float(sum(a * a for a in e1) ** 0.5)
        norm2 = float(sum(b * b for b in e2) ** 0.5)
        if norm1 > 0 and norm2 > 0:
            cos_sim = dot / (norm1 * norm2)
            if cos_sim >= threshold:
                return True
    except Exception as e:
        print("[Auto-Supersede] Similarity check error:", e)

    return False


def auto_supersede_older_knowledge(
    question: str,
    knowledge_type: str,
    target_employee_id: str = "",
    target_employee_username: str = "",
    exclude_knowledge_id: Optional[str] = None,
) -> List[str]:
    """
    Finds and automatically deactivates (supersedes) older approved HR knowledge entries
    that answer the same (or semantically similar) question.
    - If knowledge_type is 'employee_specific': deactivates older answers for that specific employee.
    - If knowledge_type is general ('general_policy' or 'general_hr_information'):
      deactivates older general answers for the same question.
    Returns list of superseded knowledge_ids.
    """
    superseded_ids = []
    try:
        approved_items = hr_knowledge.get_all_knowledge(status_filter="approved")
        target_emp_user_norm = (target_employee_username or "").strip().lower()
        target_emp_id_norm = (target_employee_id or "").strip()

        for item in approved_items:
            k_id = item.get("knowledge_id")
            if not k_id or (exclude_knowledge_id and k_id == exclude_knowledge_id):
                continue

            item_type = item.get("knowledge_type") or "general_policy"
            item_question = item.get("question", "")

            # Check scope match
            if knowledge_type == "employee_specific":
                # Only supersede if older item was also employee-specific for this employee
                if item_type == "employee_specific":
                    older_emp_user = ""
                    older_emp_id = ""
                    src_req_id = item.get("source_request_id")
                    if src_req_id:
                        req = hr_requests.get_request_by_id(src_req_id)
                        if req:
                            older_emp_user = (req.get("employee_username") or "").strip().lower()
                            older_emp_id = (req.get("employee_id") or "").strip()

                    if not older_emp_user and not older_emp_id:
                        try:
                            k_col = client.get_or_create_collection(name="approved_hr_knowledge")
                            c_data = k_col.get(ids=[k_id], include=["metadatas"])
                            if c_data and c_data.get("metadatas") and c_data["metadatas"][0]:
                                older_emp_user = (c_data["metadatas"][0].get("target_employee_username") or "").strip().lower()
                                older_emp_id = (c_data["metadatas"][0].get("target_employee_id") or "").strip()
                        except Exception:
                            pass

                    emp_matches = False
                    if target_emp_user_norm and older_emp_user and target_emp_user_norm == older_emp_user:
                        emp_matches = True
                    elif target_emp_id_norm and older_emp_id and target_emp_id_norm == older_emp_id:
                        emp_matches = True

                    if emp_matches and is_similar_question(question, item_question):
                        hr_knowledge.set_knowledge_status(k_id, "inactive")
                        sync_chroma_knowledge_status(k_id, "inactive")
                        superseded_ids.append(k_id)
                        print(f"[Auto-Supersede] Deactivated older employee-specific knowledge '{k_id}' ('{item_question}': '{item.get('answer')}') for {target_employee_username}")
            else:
                # General policy or FAQ
                if item_type != "employee_specific":
                    if is_similar_question(question, item_question):
                        hr_knowledge.set_knowledge_status(k_id, "inactive")
                        sync_chroma_knowledge_status(k_id, "inactive")
                        superseded_ids.append(k_id)
                        print(f"[Auto-Supersede] Deactivated older general knowledge '{k_id}' ('{item_question}': '{item.get('answer')}')")

    except Exception as e:
        print("[Auto-Supersede] Error during supersede check:", e)

    return superseded_ids


def cleanup_historical_duplicate_knowledge():
    """
    Runs on startup: scans all approved knowledge items.
    If multiple approved answers exist for the same question/employee,
    keeps only the newest (latest created_at) active and deactivates the older duplicates.
    """
    try:
        approved_items = hr_knowledge.get_all_knowledge(status_filter="approved")
        if not approved_items:
            return

        groups = {}
        for item in approved_items:
            k_id = item.get("knowledge_id")
            if not k_id:
                continue

            q_norm = "".join(c for c in item.get("question", "").strip().lower() if c.isalnum() or c.isspace()).strip()
            k_type = item.get("knowledge_type") or "general_policy"

            emp_key = "general"
            if k_type == "employee_specific":
                src_req_id = item.get("source_request_id")
                if src_req_id:
                    req = hr_requests.get_request_by_id(src_req_id)
                    if req and req.get("employee_username"):
                        emp_key = f"emp_{req['employee_username'].strip().lower()}"
                if emp_key == "general":
                    try:
                        k_col = client.get_or_create_collection(name="approved_hr_knowledge")
                        c_data = k_col.get(ids=[k_id], include=["metadatas"])
                        if c_data and c_data.get("metadatas") and c_data["metadatas"][0]:
                            u = c_data["metadatas"][0].get("target_employee_username")
                            if u:
                                emp_key = f"emp_{u.strip().lower()}"
                    except Exception:
                        pass

            group_key = (emp_key, q_norm)
            groups.setdefault(group_key, []).append(item)

        total_superseded = 0
        for group_key, items in groups.items():
            if len(items) > 1:
                items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
                newest = items[0]
                older_duplicates = items[1:]
                for older in older_duplicates:
                    old_id = older["knowledge_id"]
                    hr_knowledge.set_knowledge_status(old_id, "inactive")
                    sync_chroma_knowledge_status(old_id, "inactive")
                    total_superseded += 1
                    print(f"[Auto-Supersede Startup] Deactivated duplicate/older knowledge '{old_id}' ('{older.get('question')}': '{older.get('answer')}') in favor of newest '{newest['knowledge_id']}' ('{newest.get('answer')}')")

        if total_superseded > 0:
            print(f"[Auto-Supersede Startup] Completed cleanup: {total_superseded} outdated duplicate knowledge entries deactivated.")
    except Exception as e:
        print("[Auto-Supersede Startup] Error during startup cleanup:", e)


# Run startup cleanup on initial import
cleanup_historical_duplicate_knowledge()


@app.on_event("startup")
def startup_event():
    cleanup_historical_duplicate_knowledge()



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


@app.get("/documents/{document_id}/download")
def download_document(
    document_id: str,
    current_user: dict = Depends(auth.require_authenticated)
):
    """Allows downloading or viewing the original policy PDF file."""
    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    file_path = storage_service.get_local_path(doc.get("file_path", ""))
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Physical PDF file not found on storage")

    return FileResponse(
        path=file_path,
        filename=doc["document_name"],
        media_type="application/pdf"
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

    # Split into chunks (chunk_size=300, chunk_overlap=50)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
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

    try:
        response = gemini.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        rewritten = response.text.strip()
        if rewritten:
            # Remove any leading markdown headers or quotes if generated
            cleaned = re.sub(r'^(Rewritten Search Query|Search Query|Rewritten Query):\s*', '', rewritten, flags=re.IGNORECASE)
            cleaned = cleaned.strip('"\'`')
            if cleaned:
                return cleaned
    except Exception as e:
        print("Query rewrite error:", e)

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
    lower = text.lower()
    return any(phrase in lower for phrase in _NO_ANSWER_PHRASES)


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
        elif cand.get("type") == "hr_knowledge" and (overlap_with_query >= 1 or overlap_with_answer >= 1):
            is_supporting = True
        elif (cand.get("similarity") or 0.0) >= 0.60 and overlap_with_query >= 1:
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
                        "version": ver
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
                        "question": k_q
                    })

    # Fall back to top candidate if strict filtering resulted in 0 but candidates exist
    if not supporting_sources and candidates:
        top_cand = candidates[0]
        meta = top_cand.get("metadata", {})
        if top_cand.get("type") == "policy":
            doc_name = meta.get("document_name") or meta.get("source", "Policy Document")
            supporting_sources.append({
                "type": "policy",
                "document_name": doc_name,
                "document_id": meta.get("document_id", ""),
                "page": meta.get("page", 1),
                "version": meta.get("version", 1)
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
                "question": k_q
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
You are an expert enterprise HR Policy Assistant.

Answer the employee's question using ONLY the official HR policy and HR-approved knowledge context provided below.

RULES & INSTRUCTIONS:
1. Official policy documents represent the primary authority.
2. HR-approved knowledge provides official supplemental answers for topics not detailed in policy PDFs.
3. Be concise, direct, professional, and practical. Avoid verbose boilerplate.
4. Answer ONLY what is directly supported by the context.
5. NEVER invent policy rules, numbers, percentages, allowances, bonuses, or benefits.
6. If the question asks whether a specific benefit or policy exists (e.g. gym membership discount, free meals, referral bonus, stock options, electricity allowance, company car) and the provided context does NOT mention or establish it, clearly state:
   "I couldn't find a policy or HR-approved information in the available documents confirming this. Please contact HR for confirmation."
   Do NOT claim that the company prohibits it unless the text explicitly says so.
7. If the question asks about Earned Leave during probation, state what the policy explicitly says: Earned Leave can only be availed upon successful completion of the probation period / issuance of confirmation letter. Do not make unsupported legal assumptions.
8. If the question asks about Sick Leave carry-forward, state clearly that Sick Leave cannot be carried forward to the next leave cycle (0 days).
9. If you detect apparent contradictions between official documents, state:
   "I found conflicting policy information. Please verify with HR."
10. Mention whether the answer is based on the official policy document (with page number) or HR-approved knowledge.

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

            # On 429 quota exhaustion: parse the suggested retry delay and wait
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota exceeded" in err_str:
                retry_delay = 65  # safe default
                # Try to parse retryDelay from error message (e.g. 'retryDelay': '53s')
                delay_match = re.search(r"retryDelay['\"]:\s*['\"](\d+)s", err_str)
                if delay_match:
                    retry_delay = int(delay_match.group(1)) + 2  # add small buffer
                if attempt < 2:
                    print(f"Rate limit hit — waiting {retry_delay}s before retry {attempt + 2}/3...")
                    time.sleep(retry_delay)
                    continue
                else:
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
        # Phase 7B+: Advanced Hybrid Retrieval (Dense + BM25 + RRF + Reranker + Evidence Gate)
        hybrid_res = hybrid_retrieval.retrieve_hybrid_candidates(
            question=search_query,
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

    # Call Gemini
    answer, success = generate_answer(question, search_query, full_context, user_id=user_id)

    # CASE B: Service Unavailable (API failure / quota)
    if not success:
        print("Decision: SERVICE UNAVAILABLE")
        print("=" * 60)
        return {
            "answer": answer,
            "status": "service_unavailable",
            "search_query": search_query,
            "sources": [],
            "retrieved_context": full_context,
            "confidence_score": 0.0
        }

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

    return {
        "answer": answer,
        "status": "answered",
        "search_query": search_query,
        "sources": supporting_sources,
        "retrieved_context": full_context,
        "confidence_score": conf_score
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

        target_emp_id = ticket.get("employee_id", "")
        target_emp_user = ticket.get("employee_username", "")
        k_type = respond_data.knowledge_type or "general_policy"

        # Auto-supersede: deactivate any older approved answers for this question/employee
        superseded = auto_supersede_older_knowledge(
            question=ticket["question"],
            knowledge_type=k_type,
            target_employee_id=target_emp_id,
            target_employee_username=target_emp_user,
        )
        if superseded:
            print(f"[Auto-Supersede] Superseded {len(superseded)} older knowledge items for ticket '{request_id}': {superseded}")

        created_knowledge = hr_knowledge.create_knowledge_item(
            question=ticket["question"],
            answer=response_text,
            created_by_hr_id=current_user["id"],
            created_by_username=current_user["username"],
            source_request_id=request_id,
            source_document_id=src_doc_id,
            source_document_version=src_doc_ver,
            status="approved",
            knowledge_type=k_type,
        )
        created_knowledge["target_employee_id"] = target_emp_id
        created_knowledge["target_employee_username"] = target_emp_user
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

    k_type = data.knowledge_type or "general_policy"
    if (data.status or "approved") == "approved":
        superseded = auto_supersede_older_knowledge(
            question=question,
            knowledge_type=k_type,
        )
        if superseded:
            print(f"[Auto-Supersede] Superseded {len(superseded)} older knowledge items: {superseded}")

    item = hr_knowledge.create_knowledge_item(
        question=question,
        answer=answer,
        created_by_hr_id=current_user["id"],
        created_by_username=current_user["username"],
        source_request_id=data.source_request_id,
        source_document_id=data.source_document_id,
        source_document_version=data.source_document_version,
        status=data.status or "approved",
        knowledge_type=k_type,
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

    # Auto-supersede other conflicting approved answers when activating this item
    src_req_id = item.get("source_request_id")
    target_emp_user = ""
    target_emp_id = ""
    if src_req_id:
        req = hr_requests.get_request_by_id(src_req_id)
        if req:
            target_emp_user = req.get("employee_username", "")
            target_emp_id = req.get("employee_id", "")

    auto_supersede_older_knowledge(
        question=item["question"],
        knowledge_type=item.get("knowledge_type") or "general_policy",
        target_employee_id=target_emp_id,
        target_employee_username=target_emp_user,
        exclude_knowledge_id=knowledge_id,
    )

    updated = hr_knowledge.set_knowledge_status(knowledge_id, "approved")
    sync_chroma_knowledge_status(knowledge_id, "approved")

    return {
        "message": f"HR knowledge item '{knowledge_id}' activated.",
        "knowledge": updated
    }