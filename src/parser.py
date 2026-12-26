"""Resume parser: PDF -> text -> structured JSON (skills, education, projects...).

Run:  python -m src.parser path/to/resume.pdf
"""
import json
import sys

import pymupdf as fitz

from src.llm import ask_json

SYSTEM = "You extract structured data from resumes. Never invent information that is not in the text."

PROMPT = """Extract this resume into JSON with exactly these keys:
{{
  "name": string,
  "education": [string],
  "skills": [string],            // individual technical skills, tools, languages, frameworks
  "projects": [{{"name": string, "description": string}}],
  "experience": [string],        // internships / jobs, one line each
  "summary": string              // 2 sentence profile of the candidate
}}
If something is missing use an empty list or empty string.

RESUME TEXT:
{text}
"""


def extract_text(pdf_path: str) -> str:
    with fitz.open(pdf_path) as doc:
        return "\n".join(page.get_text() for page in doc).strip()


def parse_resume(text: str) -> dict:
    if len(text) < 50:
        raise ValueError("Resume text is almost empty. Is the PDF a scanned image?")
    return ask_json(PROMPT.format(text=text[:8000]), system=SYSTEM)


def parse_pdf(pdf_path: str) -> dict:
    return parse_resume(extract_text(pdf_path))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.parser path/to/resume.pdf")
    print(json.dumps(parse_pdf(sys.argv[1]), indent=2))
