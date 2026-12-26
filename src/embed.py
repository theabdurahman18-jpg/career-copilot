"""Build the vector index of job postings (ChromaDB + sentence-transformers).

Run once:  python -m src.embed
"""
import pandas as pd
import chromadb

DB_DIR = "chroma_db"
COLLECTION = "jobs"
EMBED_MODEL = "all-MiniLM-L6-v2"
_model = None


def get_model():
    """Load the embedding model once (first run downloads ~90 MB)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def job_to_text(row) -> str:
    # The model only reads ~256 tokens, so we keep title + start of the description.
    return f"{row['title']} at {row['company']}. {row['location']}. {str(row['description'])[:1500]}"


def build_index(csv_path: str = "data/jobs.csv", batch: int = 64):
    df = pd.read_csv(csv_path).fillna("")
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    model = get_model()
    for i in range(0, len(df), batch):
        chunk = df.iloc[i:i + batch]
        texts = [job_to_text(r) for _, r in chunk.iterrows()]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()
        col.add(
            ids=[str(x) for x in chunk["id"]],
            embeddings=embeddings,
            documents=[str(d) for d in chunk["description"]],
            metadatas=[{"title": r["title"], "company": r["company"], "location": r["location"]}
                       for _, r in chunk.iterrows()],
        )
        print(f"Indexed {min(i + batch, len(df))}/{len(df)}")
    print("Done. Jobs in index:", col.count())


if __name__ == "__main__":
    build_index()
