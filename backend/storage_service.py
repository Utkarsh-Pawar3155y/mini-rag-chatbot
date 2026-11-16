"""
storage_service.py
------------------
Unified Document Storage Abstraction for HR Policy PDFs.

Supports two storage backends:
1. 'local' (default):
   Saves files to the local directory (DOCUMENTS_DIR). Can also be mapped to a
   cloud persistent disk / volume (e.g., Railway Volume, Docker Volume).

2. 's3' (Cloud Object Storage):
   Saves files to any S3-compatible cloud object store:
   - AWS S3
   - Cloudflare R2
   - Supabase Storage (via S3 endpoint)
   - MinIO / Backblaze B2

If S3 variables are not configured, it gracefully and transparently defaults
to local disk storage with zero configuration needed.
"""

import os
import re
import shutil
from typing import Optional, Tuple
from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DOCUMENTS_DIR = os.path.join(BACKEND_DIR, "data", "documents")

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", DEFAULT_DOCUMENTS_DIR)
os.makedirs(DOCUMENTS_DIR, exist_ok=True)

# Cloud Object Storage (S3 / Supabase / Cloudflare R2) Configuration
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "").strip()
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "").strip() or None
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "").strip()
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
AWS_REGION = os.getenv("AWS_REGION", "us-east-1").strip()

STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "").lower().strip()
if not STORAGE_BACKEND:
    STORAGE_BACKEND = "s3" if (S3_BUCKET_NAME and AWS_ACCESS_KEY_ID) else "local"

_s3_client = None


def is_cloud_storage() -> bool:
    """Returns True if cloud object storage (S3-compatible) is enabled."""
    return STORAGE_BACKEND == "s3" and bool(S3_BUCKET_NAME)


def get_s3_client():
    """Initializes and caches the boto3 S3 client."""
    global _s3_client
    if _s3_client is None:
        import boto3
        from botocore.config import Config

        cfg = Config(signature_version="s3v4") if S3_ENDPOINT_URL else None

        client_kwargs = {
            "service_name": "s3",
            "region_name": AWS_REGION,
            "aws_access_key_id": AWS_ACCESS_KEY_ID,
            "aws_secret_access_key": AWS_SECRET_ACCESS_KEY,
        }
        if S3_ENDPOINT_URL:
            client_kwargs["endpoint_url"] = S3_ENDPOINT_URL
        if cfg:
            client_kwargs["config"] = cfg

        _s3_client = boto3.client(**client_kwargs)
    return _s3_client


def save_pdf(file_obj, filename: str) -> Tuple[str, str]:
    """
    Saves an uploaded PDF file.
    
    Returns:
        (stored_reference, local_file_path)
        - stored_reference: String saved into the document_registry database
                            (e.g., local file path or s3://bucket/key).
        - local_file_path: Local filesystem path where the file is available
                           immediately for PyPDFLoader text extraction.
    """
    # 1. Always save a copy to the local documents directory for indexing
    local_path = os.path.join(DOCUMENTS_DIR, filename)
    with open(local_path, "wb") as buffer:
        shutil.copyfileobj(file_obj, buffer)

    # 2. If cloud S3 is enabled, upload to S3 bucket
    if is_cloud_storage():
        try:
            s3 = get_s3_client()
            s3_key = f"documents/{filename}"
            s3.upload_file(
                Filename=local_path,
                Bucket=S3_BUCKET_NAME,
                Key=s3_key,
                ExtraArgs={"ContentType": "application/pdf"}
            )
            print(f"[Storage] Uploaded {filename} to S3 bucket: {S3_BUCKET_NAME}/{s3_key}")
            stored_reference = f"s3://{S3_BUCKET_NAME}/{s3_key}"
            return stored_reference, local_path
        except Exception as e:
            print(f"[Storage] Warning: S3 upload failed ({e}), falling back to local path.")
            return local_path, local_path

    return local_path, local_path


def get_local_path(stored_reference: str) -> str:
    """
    Given a stored reference (local path or s3:// URI), ensures the file is
    available on the local filesystem and returns its absolute path.
    """
    if stored_reference.startswith("s3://"):
        parts = stored_reference[5:].split("/", 1)
        bucket = parts[0]
        key = parts[1]
        filename = os.path.basename(key)
        local_path = os.path.join(DOCUMENTS_DIR, filename)

        if not os.path.exists(local_path):
            s3 = get_s3_client()
            print(f"[Storage] Downloading from S3: {bucket}/{key} -> {local_path}")
            s3.download_file(bucket, key, local_path)

        return local_path

    # Local file path
    if os.path.exists(stored_reference):
        return stored_reference

    basename = os.path.basename(stored_reference)
    clean_name = re.sub(r"^doc_[a-f0-9]+_", "", basename)

    # Search candidates across DOCUMENTS_DIR, bundled documents, and fallback dirs
    search_dirs = [
        DOCUMENTS_DIR,
        DEFAULT_DOCUMENTS_DIR,
        os.path.join(BACKEND_DIR, "bundled_documents"),
        os.path.join("/app", "bundled_documents"),
        os.path.join(BACKEND_DIR, "data", "documents"),
        os.path.join("/app", "data", "documents"),
        os.path.join(os.getcwd(), "bundled_documents"),
        os.path.join(os.getcwd(), "backend", "bundled_documents"),
        os.path.join(os.getcwd(), "data", "documents"),
        os.path.join(os.getcwd(), "backend", "data", "documents"),
    ]

    for candidate_dir in search_dirs:
        if not os.path.exists(candidate_dir):
            continue

        # Direct match on basename
        p1 = os.path.join(candidate_dir, basename)
        if os.path.exists(p1):
            if candidate_dir != DOCUMENTS_DIR:
                try:
                    os.makedirs(DOCUMENTS_DIR, exist_ok=True)
                    target = os.path.join(DOCUMENTS_DIR, basename)
                    if not os.path.exists(target):
                        shutil.copy2(p1, target)
                except Exception:
                    pass
            return p1

        # Match on clean filename (stripped doc_id prefix)
        p2 = os.path.join(candidate_dir, clean_name)
        if os.path.exists(p2):
            if candidate_dir != DOCUMENTS_DIR:
                try:
                    os.makedirs(DOCUMENTS_DIR, exist_ok=True)
                    target = os.path.join(DOCUMENTS_DIR, basename)
                    if not os.path.exists(target):
                        shutil.copy2(p2, target)
                except Exception:
                    pass
            return p2

        # Fuzzy match on filenames inside candidate_dir
        try:
            for fname in os.listdir(candidate_dir):
                if clean_name.lower() in fname.lower() or fname.lower() in clean_name.lower():
                    matched = os.path.join(candidate_dir, fname)
                    if os.path.isfile(matched):
                        if candidate_dir != DOCUMENTS_DIR:
                            try:
                                os.makedirs(DOCUMENTS_DIR, exist_ok=True)
                                target = os.path.join(DOCUMENTS_DIR, basename)
                                if not os.path.exists(target):
                                    shutil.copy2(matched, target)
                            except Exception:
                                pass
                        return matched
        except Exception:
            pass

    return stored_reference


print(f"[Storage] Backend: {STORAGE_BACKEND.upper()} (Dir: {DOCUMENTS_DIR})")
