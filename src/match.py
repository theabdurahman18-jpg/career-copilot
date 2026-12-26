"""Match a parsed resume to the indexed job postings.

Run:  python -m src.match path/to/resume.pdf
"""
import re
import sys

from src.embed import get_collection, get_model

SENIOR = re.compile(r"\b(senior|sr|lead|principal|staff|director|manager|architect|iii|iv|v)\b", re.I)
JUNIOR = re.compile(r"\b(intern|internship|junior|jr|entry|graduate|trainee|fresher|associate)\b", re.I)


def profile_to_query(profile: dict) -> str:
    skills = ", ".join(profile.get("skills", []))
    projects = "; ".join(f"{p.get('name', '')}: {p.get('description', '')}" for p in profile.get("projects", []))
    return f"{profile.get('summary', '')} Skills: {skills}. Projects: {projects}"


def find_matches(profile: dict, k: int = 10, entry_level: bool = True) -> list:
    query = profile_to_query(profile)
    emb = get_model().encode([query]).tolist()
    res = get_collection().query(query_embeddings=emb, n_results=k * 4,
                                 include=["metadatas", "documents", "distances"])
    skills = [s.lower() for s in profile.get("skills", []) if s.strip()]
    out = []
    for meta, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0]):
        score = max(0.0, 1 - dist) * 100
        if entry_level:
            if SENIOR.search(meta["title"]):
                score -= 15
            if JUNIOR.search(meta["title"]):
                score += 5
        low = doc.lower()
        out.append({
            **meta,
            "score": round(score, 1),
            "matched_skills": [s for s in skills if s in low],
            "description": doc,
        })
    out.sort(key=lambda m: m["score"], reverse=True)
    return out[:k]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.match path/to/resume.pdf")
    from src.parser import parse_pdf
    profile = parse_pdf(sys.argv[1])
    for i, m in enumerate(find_matches(profile), 1):
        print(f"{i}. {m['title']} | {m['company']} | {m['location']} | score {m['score']}")
        print(f"   matched skills: {', '.join(m['matched_skills']) or '-'}")