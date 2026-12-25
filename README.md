# Career Copilot

An agentic RAG assistant that reads your resume, matches you to internship postings, and generates a tailored resume, cover letter and learning plan.

## Status
- [x] Day 1: project setup, LLM client
- [ ] Day 2: collect and clean job postings
- [ ] Day 3: resume parser

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
# put your Groq key in .env
python test_llm.py
```

## Structure
```
data/    job postings (jobs.csv)
src/     parser, embed, match, agents, llm
eval/    test questions and results
app.py   Streamlit UI
```
