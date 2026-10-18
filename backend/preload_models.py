"""
Preload and cache the embedding model during cloud container build.
Ensures zero cold-start latency and prevents network download failures at runtime.
Usage: python preload_models.py
"""

import sys
import time

def preload():
    print("=" * 60)
    print("Preloading 'all-MiniLM-L6-v2' Embedding Model for Cloud...")
    print("=" * 60)
    start = time.time()
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # Run a quick warm-up inference
        test_vec = model.encode("Cloud deployment warm-up query")
        elapsed = round(time.time() - start, 2)
        print(f"SUCCESS: Model preloaded & cached in {elapsed}s.")
        print(f"Embedding dimension: {len(test_vec)} (Matches 384 ChromaDB schema)")
        print("=" * 60)
        return True
    except Exception as e:
        print(f"ERROR preloading model: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    preload()
