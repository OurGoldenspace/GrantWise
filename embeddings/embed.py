"""
embed.py — Embedding pipeline for GrantWise Atlantic
Converts chunks into vector embeddings and stores them in ChromaDB.
"""

import json
import os
from typing import List, Dict

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


# ── Constants ────────────────────────────────────────────────────────────────
CHROMA_PATH     = "chroma_db"
COLLECTION_NAME = "grantwise_atlantic"
MODEL_NAME      = "all-MiniLM-L6-v2"   # Fast, free, excellent for semantic search
CHUNKS_PATH     = "data/processed/chunks.json"


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client."""
    os.makedirs(CHROMA_PATH, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection(client: chromadb.PersistentClient):
    """Get existing collection or create a new one."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}   # Use cosine similarity
    )


def load_chunks(path: str = CHUNKS_PATH) -> List[Dict]:
    """Load processed chunks from JSON file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Chunks file not found at '{path}'. "
            "Run ingest/pipeline.py first."
        )
    with open(path) as f:
        return json.load(f)


def embed_and_store(
    chunks: List[Dict],
    reset: bool = False
) -> chromadb.Collection:
    """
    Embed all chunks using Sentence Transformers
    and store them in ChromaDB.

    Args:
        chunks: List of chunk dicts from chunker.py
        reset:  If True, clear the collection before inserting

    Returns:
        The ChromaDB collection
    """
    print(f"🔧 Loading embedding model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    client     = get_chroma_client()
    collection = get_or_create_collection(client)

    if reset:
        print("🗑️  Resetting collection...")
        client.delete_collection(COLLECTION_NAME)
        collection = get_or_create_collection(client)

    # Check how many are already embedded
    existing = collection.count()
    if existing > 0 and not reset:
        print(f"ℹ️  Collection already has {existing} embeddings.")
        print("   Pass reset=True to re-embed from scratch.")
        return collection

    # Extract texts for embedding
    texts = [chunk['text'] for chunk in chunks]

    print(f"⚡ Embedding {len(texts)} chunks ...")
    print(f"   This may take 1–2 minutes on first run...")

    # Batch embed — sentence transformers handles batching internally
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32
    )

    # Prepare ChromaDB inputs
    ids        = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas  = []

    for chunk in chunks:
        # ChromaDB metadata values must be str, int, float, or bool
        metadatas.append({
            'program_name': str(chunk.get('program_name', '')),
            'province':     str(chunk.get('province', '')),
            'funder':       str(chunk.get('funder', '')),
            'category':     str(chunk.get('category', '')),
            'source_url':   str(chunk.get('source_url', '')),
            'chunk_index':  int(chunk.get('chunk_index', 0)),
            'word_count':   int(chunk.get('word_count', 0)),
        })

    # Store in ChromaDB
    print("💾 Storing embeddings in ChromaDB ...")
    collection.add(
        ids        = ids,
        embeddings = [e.tolist() for e in embeddings],
        documents  = texts,
        metadatas  = metadatas
    )

    print(f"✅ Stored {collection.count()} embeddings in ChromaDB")
    return collection


def similarity_search(
    query: str,
    province_filter: str = None,
    n_results: int = 10,
    model: SentenceTransformer = None
) -> List[Dict]:
    """
    Search ChromaDB for chunks most similar to the query.

    Args:
        query:           User's business description / question
        province_filter: "NB", "NS", "PEI", "NL" — or None for all
        n_results:       Number of chunks to retrieve
        model:           Optional pre-loaded model (avoids reloading)

    Returns:
        List of result dicts with text, metadata, and distance score
    """
    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    client     = get_chroma_client()
    collection = get_or_create_collection(client)

    if collection.count() == 0:
        raise ValueError(
            "ChromaDB collection is empty. Run embed.py first."
        )

    # Build province filter — always include federal (ALL) programs
    where_filter = None
    if province_filter and province_filter != 'ALL':
        where_filter = {
            "$or": [
                {"province": {"$eq": province_filter}},
                {"province": {"$eq": "ALL"}}
            ]
        }

    # Embed the query
    query_embedding = model.encode([query])[0].tolist()

    # Query ChromaDB
    results = collection.query(
        query_embeddings = [query_embedding],
        n_results        = min(n_results, collection.count()),
        where            = where_filter,
        include          = ['documents', 'metadatas', 'distances']
    )

    # Format results
    formatted = []
    for i in range(len(results['ids'][0])):
        formatted.append({
            'text':         results['documents'][0][i],
            'metadata':     results['metadatas'][0][i],
            'distance':     results['distances'][0][i],
            'relevance':    round(1 - results['distances'][0][i], 3),
                            # cosine distance → similarity score
        })

    return formatted


def get_collection_stats() -> Dict:
    """Return stats about the current ChromaDB collection."""
    client     = get_chroma_client()
    collection = get_or_create_collection(client)
    count      = collection.count()

    if count == 0:
        return {"total_chunks": 0}

    # Sample all metadata for stats
    sample = collection.get(include=['metadatas'])
    metadatas = sample['metadatas']

    province_counts  = {}
    category_counts  = {}
    program_names    = set()

    for m in metadatas:
        p = m.get('province', 'unknown')
        c = m.get('category', 'unknown')
        n = m.get('program_name', '')
        province_counts[p]  = province_counts.get(p, 0) + 1
        category_counts[c]  = category_counts.get(c, 0) + 1
        program_names.add(n)

    return {
        "total_chunks":    count,
        "unique_programs": len(program_names),
        "by_province":     province_counts,
        "by_category":     category_counts,
    }


# ── Run embedding pipeline ───────────────────────────────────────────────────
if __name__ == "__main__":

    # Load chunks
    print("\n🚀 GrantWise Atlantic — Embedding Pipeline\n")
    chunks = load_chunks()
    print(f"📦 Loaded {len(chunks)} chunks from {CHUNKS_PATH}\n")

    # Embed and store
    collection = embed_and_store(chunks, reset=True)

    # Print stats
    stats = get_collection_stats()
    print(f"\n{'='*55}")
    print(f"📊 Collection Stats:")
    print(f"   Total chunks    : {stats['total_chunks']}")
    print(f"   Unique programs : {stats['unique_programs']}")

    print(f"\n   By province:")
    labels = {
        'ALL': 'Federal/Pan-Atlantic',
        'NB':  'New Brunswick',
        'NS':  'Nova Scotia',
        'PEI': 'Prince Edward Island',
        'NL':  'Newfoundland & Labrador'
    }
    for province, count in sorted(stats['by_province'].items()):
        print(f"     {labels.get(province, province):<30} {count}")

    print(f"\n   By category:")
    for category, count in sorted(stats['by_category'].items()):
        print(f"     {category:<20} {count}")

    # ── Quick test: run a sample similarity search ───────────────────────────
    print(f"\n{'='*55}")
    print("🔍 Test Search: 'seafood equipment purchase New Brunswick'\n")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)

    results = similarity_search(
        query           = "I run a small seafood processing company in New Brunswick and want to buy new refrigeration equipment",
        province_filter = "NB",
        n_results       = 5,
        model           = model
    )

    for i, r in enumerate(results):
        print(f"  Result {i+1} — Relevance: {r['relevance']}")
        print(f"  Program : {r['metadata']['program_name']}")
        print(f"  Province: {r['metadata']['province']}")
        print(f"  Text    : {r['text'][:150]}...")
        print()

    print("✅ Embedding pipeline complete and search working!")