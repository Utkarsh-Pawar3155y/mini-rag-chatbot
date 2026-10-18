"""
migrate_chroma_to_cloud.py
--------------------------
One-time script to copy all data from local ChromaDB (chroma_db/) to a
remote ChromaDB server.

Usage:
    1. Set CHROMA_HOST (and optionally CHROMA_PORT, CHROMA_AUTH_TOKEN) in .env
    2. Run:  python migrate_chroma_to_cloud.py
    
This script reads from the local PersistentClient and writes to the remote
HttpClient.  It is safe to run multiple times — it skips IDs that already
exist on the remote.
"""

import os
import sys
import chromadb
from dotenv import load_dotenv

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

load_dotenv()

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CHROMA_PATH = os.path.join(BACKEND_DIR, "chroma_db")

raw_host = os.getenv("CHROMA_HOST", "").strip()
CHROMA_HOST = raw_host.replace("https://", "").replace("http://", "").split("/")[0]
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "443" if "railway.app" in raw_host or "render.com" in raw_host else "8000"))
CHROMA_SSL = os.getenv("CHROMA_SSL", "").lower() in ("true", "1") or CHROMA_PORT == 443 or "railway.app" in CHROMA_HOST or "render.com" in CHROMA_HOST
CHROMA_AUTH_TOKEN = os.getenv("CHROMA_AUTH_TOKEN", "").strip()


def main():
    if not CHROMA_HOST:
        print("ERROR: CHROMA_HOST is not set in .env — nothing to migrate to.")
        sys.exit(1)

    if not os.path.exists(LOCAL_CHROMA_PATH):
        print(f"ERROR: Local ChromaDB directory not found: {LOCAL_CHROMA_PATH}")
        sys.exit(1)

    # ── Source: Local ──
    print(f"[Source]  Local ChromaDB at: {LOCAL_CHROMA_PATH}")
    local_client = chromadb.PersistentClient(path=LOCAL_CHROMA_PATH)

    # ── Destination: Remote ──
    http_kwargs = {"host": CHROMA_HOST, "port": CHROMA_PORT, "ssl": CHROMA_SSL}
    if CHROMA_AUTH_TOKEN:
        http_kwargs["headers"] = {"Authorization": f"Bearer {CHROMA_AUTH_TOKEN}"}
    print(f"[Dest]    Remote ChromaDB at: https://{CHROMA_HOST}:{CHROMA_PORT} (ssl={CHROMA_SSL})")
    remote_client = chromadb.HttpClient(**http_kwargs)

    # Test connection
    try:
        heartbeat = remote_client.heartbeat()
        print(f"[OK]      Remote server heartbeat: {heartbeat}\n")
    except Exception as e:
        print(f"ERROR: Cannot reach remote ChromaDB — {e}")
        sys.exit(1)

    # ── Migrate each collection ──
    COLLECTIONS_TO_MIGRATE = ["pdf_data", "approved_hr_knowledge"]

    for col_name in COLLECTIONS_TO_MIGRATE:
        print(f"--- Migrating collection: {col_name} ---")

        # Get local collection
        try:
            local_col = local_client.get_collection(name=col_name)
        except Exception:
            print(f"  [SKIP] Collection '{col_name}' does not exist locally.\n")
            continue

        local_count = local_col.count()
        print(f"  Local items: {local_count}")

        if local_count == 0:
            print(f"  [SKIP] No data to migrate.\n")
            continue

        # Get all data from local
        local_data = local_col.get(include=["documents", "metadatas", "embeddings"])

        # Create remote collection
        remote_col = remote_client.get_or_create_collection(name=col_name)
        existing_count = remote_col.count()
        print(f"  Remote items (before): {existing_count}")

        # Filter out IDs that already exist on remote
        ids = local_data["ids"]
        documents = local_data["documents"]
        metadatas = local_data["metadatas"]
        embeddings = local_data["embeddings"]

        if existing_count > 0:
            existing_data = remote_col.get()
            existing_ids = set(existing_data["ids"])
            new_indices = [i for i, id_ in enumerate(ids) if id_ not in existing_ids]
            if not new_indices:
                print(f"  [SKIP] All {local_count} items already exist on remote.\n")
                continue
            ids = [ids[i] for i in new_indices]
            documents = [documents[i] for i in new_indices]
            metadatas = [metadatas[i] for i in new_indices]
            embeddings = [embeddings[i] for i in new_indices]

        # ChromaDB has a batch limit (usually ~5000). Upload in batches.
        BATCH_SIZE = 500
        total = len(ids)
        for start in range(0, total, BATCH_SIZE):
            end = min(start + BATCH_SIZE, total)
            remote_col.add(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=embeddings[start:end],
            )
            print(f"  Uploaded batch {start+1}-{end} of {total}")

        final_count = remote_col.count()
        print(f"  Remote items (after): {final_count}")
        print(f"  ✅ Migration complete for '{col_name}'!\n")

    print("=" * 50)
    print("🎉 All collections migrated successfully!")
    print("You can now set CHROMA_HOST in .env and start the backend.")


if __name__ == "__main__":
    main()
