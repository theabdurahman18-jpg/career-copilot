"""Day 2: clean a raw jobs CSV (e.g. from Kaggle) into data/jobs.csv.

Usage (from project root):
    python -m src.clean_jobs postings.csv
"""
import argparse
import html
import re
from pathlib import Path

import pandas as pd

CANDIDATES = {
    "title": ["title", "job_title", "jobtitle", "job title", "position", "role", "name"],
    "company": ["company", "company_name", "company name", "employer", "organization"],
    "location": ["location", "job_location", "city", "place", "work_location"],
    "description": ["description", "job_description", "job description", "details", "summary", "jobdescription"],
}
DEFAULT_KEYWORDS = "data,machine learning,ml,ai,python,analyst,intern,software,full stack,deep learning,nlp"


def find_col(df, names):
    lower = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def clean_text(s) -> str:
    if pd.isna(s):
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^\S\n]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="data/jobs.csv")
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--min-desc", type=int, default=200)
    ap.add_argument("--keywords", default=DEFAULT_KEYWORDS)
    ap.add_argument("--nrows", type=int, default=30000, help="max raw rows to read")
    args = ap.parse_args()

    df = pd.read_csv(args.input, on_bad_lines="skip", encoding_errors="replace", nrows=args.nrows)
    print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

    cols = {k: find_col(df, v) for k, v in CANDIDATES.items()}
    if not cols["title"] or not cols["description"]:
        raise SystemExit(f"Could not find title/description columns. Detected: {cols}")
    print("Using columns:", cols)

    out = pd.DataFrame({
        "title": df[cols["title"]].map(clean_text),
        "company": df[cols["company"]].map(clean_text) if cols["company"] else "Unknown",
        "location": df[cols["location"]].map(clean_text) if cols["location"] else "Unknown",
        "description": df[cols["description"]].map(clean_text),
    })

    out = out[out["description"].str.len() >= args.min_desc]
    out = out.drop_duplicates(subset=["title", "company"]).drop_duplicates(subset=["description"])

    kws = [k.strip().lower() for k in args.keywords.split(",") if k.strip()]
    pattern = r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b"
    text = out["title"].str.lower()
    out = out[text.str.contains(pattern, regex=True)]

    out = out.head(args.max).reset_index(drop=True)
    out.insert(0, "id", range(1, len(out) + 1))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out)} postings to {args.out}")
    print(out[["id", "title", "company", "location"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()