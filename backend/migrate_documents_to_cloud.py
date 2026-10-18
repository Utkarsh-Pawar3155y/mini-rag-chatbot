"""
migrate_documents_to_cloud.py
-----------------------------
One-time script to migrate all local PDF policy files to Cloud Object Storage
(AWS S3, Cloudflare R2, or Supabase Storage).

Usage:
    1. (Optional) Set S3 credentials in backend/.env:
       S3_BUCKET_NAME=my-company-hr-documents
       AWS_ACCESS_KEY_ID=...
       AWS_SECRET_ACCESS_KEY=...
       AWS_REGION=us-east-1 (or 'auto' for Cloudflare R2)
       S3_ENDPOINT_URL=... (optional, for Cloudflare R2 / Supabase S3)

    2. Run:
       python migrate_documents_to_cloud.py

If S3 credentials are NOT configured, this script will explain how your files
are safely managed via persistent directory / volume mounts on cloud hosts
like Railway.
"""

import os
import sys
from dotenv import load_dotenv

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", os.path.join(BACKEND_DIR, "data", "documents"))

import storage_service
from db_utils import get_connection, sql, dict_rows, is_postgres
import document_registry


def main():
    print("=" * 60)
    print("HR Policy PDF Documents Cloud Storage Migration")
    print("=" * 60)
    print(f"Local Documents Directory: {DOCUMENTS_DIR}")

    if not os.path.exists(DOCUMENTS_DIR):
        print(f"Directory not found: {DOCUMENTS_DIR}")
        return

    files = [f for f in os.listdir(DOCUMENTS_DIR) if f.lower().endswith(".pdf")]
    print(f"Found {len(files)} PDF document files locally.\n")

    if not storage_service.is_cloud_storage():
        print("[INFO] Cloud S3 Object Storage is NOT enabled.")
        print("Your documents are currently configured to use persistent disk / volume storage.")
        print("-" * 60)
        print("You have two production options for PDF files:")
        print("1. Cloud Persistent Volume (Recommended if using Railway):")
        print("   - Simply attach a Volume to your backend service in Railway at:")
        print("     /app/backend/data/documents")
        print("   - All uploaded PDFs will automatically persist across redeployments.")
        print()
        print("2. Cloud Object Storage (AWS S3 / Cloudflare R2 / Supabase Storage):")
        print("   - Set S3_BUCKET_NAME, AWS_ACCESS_KEY_ID, and AWS_SECRET_ACCESS_KEY in .env")
        print("   - Re-run this script to automatically upload all PDFs to your bucket.")
        print("=" * 60)
        return

    # S3 is configured!
    s3 = storage_service.get_s3_client()
    bucket = storage_service.S3_BUCKET_NAME
    print(f"[Dest] S3 Bucket: {bucket}")
    print(f"[Dest] Endpoint:  {storage_service.S3_ENDPOINT_URL or 'AWS Default'}\n")

    uploaded = 0
    skipped = 0

    # Get registered documents to update database references
    all_docs = document_registry.get_all_documents()
    doc_map = {os.path.basename(d["file_path"]): d for d in all_docs if d.get("file_path")}

    for f in files:
        local_file_path = os.path.join(DOCUMENTS_DIR, f)
        s3_key = f"documents/{f}"
        s3_uri = f"s3://{bucket}/{s3_key}"

        # Check if already in S3
        already_uploaded = False
        try:
            s3.head_object(Bucket=bucket, Key=s3_key)
            already_uploaded = True
        except Exception:
            already_uploaded = False

        if already_uploaded:
            print(f"  [SKIP] Already in S3: {s3_key}")
            skipped += 1
        else:
            try:
                s3.upload_file(
                    Filename=local_file_path,
                    Bucket=bucket,
                    Key=s3_key,
                    ExtraArgs={"ContentType": "application/pdf"}
                )
                print(f"  [OK] Uploaded -> {s3_uri}")
                uploaded += 1
            except Exception as e:
                print(f"  [FAIL] Could not upload {f}: {e}")
                continue

        # Update database reference if document is registered
        if f in doc_map:
            doc_id = doc_map[f]["document_id"]
            with get_connection(sqlite_path=document_registry.DB_PATH) as conn:
                cur = conn.cursor()
                cur.execute(
                    sql("UPDATE documents SET file_path = ? WHERE document_id = ?"),
                    (s3_uri, doc_id),
                )
                conn.commit()

    print("\n" + "=" * 60)
    print(f"🎉 Migration Complete: {uploaded} uploaded, {skipped} already existed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
