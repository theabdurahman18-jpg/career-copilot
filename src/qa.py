"""RAG question answering over the indexed job postings.

Flow: question -> embed -> retrieve top-k postings from ChromaDB -> LLM answers using only those postings.
Run:  python -m src.qa "What skills do data roles ask for most?"
"""
import sys

from src.embed import get_collection, get_model
from src.llm import ask

SYSTEM = ("You answer questions about job postings. Use ONLY the postings provided. "
          "If they do not contain the answer, say so. Mention which postings (by title and company) support your answer.")


def retrieve(question: str, k: int = 6) -> list:
    emb = get_model().encode([question]).tolist()
    res = get_collection().query(query_embeddings=emb, n_results=k,
                                 include=["metadatas", "documents", "distances"])
    return [{**m, "description": d, "distance": dist}
            for m, d, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0])]


def answer(question: str, k: int = 6) -> dict:
    docs = retrieve(question, k)
    context = "\n\n".join(
        f"[{i + 1}] {d['title']} at {d['company'] or 'unknown company'} ({d['location']})\n{d['description'][:1200]}"
        for i, d in enumerate(docs))
    prompt = f"POSTINGS:\n{context}\n\nQUESTION: {question}\n\nAnswer concisely, in bullet points if listing."
    return {"answer": ask(prompt, system=SYSTEM, temperature=0.2), "sources": docs}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m src.qa "your question"')
    r = answer(" ".join(sys.argv[1:]))
    print(r["answer"])
    print("\nSources:")
    for d in r["sources"]:
        print("-", d["title"], "|", d["company"])
