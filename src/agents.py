"""LangGraph agent: for one resume + one job posting, produce
  1. a skill-gap analysis
  2. a tailored resume summary + bullet suggestions
  3. a cover letter

Graph:  gap_analysis -> tailor_resume -> cover_letter -> fact_check -> END
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.llm import ask, ask_json

SYSTEM = ("You are a careful career coach for a student applying for internships. "
          "Only use facts that appear in the candidate profile. Never invent experience, "
          "degrees, companies, skills, results, or technologies used in a project. "
          "Do not add words like 'real-time', 'production', 'deployed' or 'proven' unless the profile says so.")


class State(TypedDict, total=False):
    profile: dict
    job: dict
    gap: dict
    tailored: str
    cover_letter: str
    issues: list


def _job_text(job: dict) -> str:
    return f"{job['title']} at {job.get('company') or 'the company'} ({job.get('location', '')})\n{job['description'][:3000]}"


def gap_analysis(state: State) -> State:
    prompt = f"""Compare the candidate to the job.
CANDIDATE SKILLS: {state['profile'].get('skills', [])}
CANDIDATE PROJECTS: {state['profile'].get('projects', [])}

JOB:
{_job_text(state['job'])}

Return JSON with keys:
  "required_skills": [skills the job asks for],
  "matching_skills": [candidate skills that match],
  "missing_skills": [TECHNICAL skills the candidate lacks, max 6; ignore soft skills like teaching or presenting],
  "learning_plan": [one short, concrete step per missing skill, max 6]"""
    return {"gap": ask_json(prompt, system=SYSTEM)}


def tailor_resume(state: State) -> State:
    prompt = f"""Rewrite the candidate's resume summary for this job and suggest 3 bullet rewrites.
Each bullet must restate ONE project from the profile using only technologies and results written in that project description. Do not combine projects or add technologies. Highlight these matching skills: {state['gap'].get('matching_skills', [])}.

PROFILE: {state['profile']}

JOB:
{_job_text(state['job'])}

Format:
SUMMARY: (2-3 sentences)
BULLETS:
- ...
- ...
- ..."""
    return {"tailored": ask(prompt, system=SYSTEM, temperature=0.4)}


def cover_letter(state: State) -> State:
    prompt = f"""Write a short cover letter (max 180 words) for this internship application.
Candidate name: {state['profile'].get('name', 'the candidate')}
Use 1-2 of the candidate's real projects as evidence. Be honest about areas still being learned: {state['gap'].get('missing_skills', [])}.
Do not invent facts. Start directly with 'Dear Hiring Team,'. No header, no contact lines, no placeholders in square brackets. No generic personality claims (collaborative, passionate, thrive). Mention at most 2 missing technical skills as areas you are learning.

PROFILE: {state['profile']}

JOB:
{_job_text(state['job'])}"""
    return {"cover_letter": ask(prompt, system=SYSTEM, temperature=0.5)}


def fact_check(state: State) -> State:
    prompt = f"""Check the DRAFTS below against the PROFILE. Find every claim in the drafts that the profile does not support
(invented technologies in a project, 'real-time', 'deployed models', soft-skill boasts, placeholders in [brackets], contact lines).
Rewrite both drafts so that every claim is supported by the profile. Keep the same format and length.

PROFILE: {state['profile']}

TAILORED RESUME DRAFT:
{state['tailored']}

COVER LETTER DRAFT:
{state['cover_letter']}

Return JSON with keys:
  "unsupported_claims": [short description of each problem you found, empty list if none],
  "tailored": the corrected resume text,
  "cover_letter": the corrected cover letter text"""
    out = ask_json(prompt, system=SYSTEM)
    return {
        "issues": out.get("unsupported_claims", []),
        "tailored": out.get("tailored") or state["tailored"],
        "cover_letter": out.get("cover_letter") or state["cover_letter"],
    }


def build_graph():
    g = StateGraph(State)
    g.add_node("gap_analysis", gap_analysis)
    g.add_node("tailor_resume", tailor_resume)
    g.add_node("cover_letter", cover_letter)
    g.add_node("fact_check", fact_check)
    g.set_entry_point("gap_analysis")
    g.add_edge("gap_analysis", "tailor_resume")
    g.add_edge("tailor_resume", "cover_letter")
    g.add_edge("cover_letter", "fact_check")
    g.add_edge("fact_check", END)
    return g.compile()


def run_agent(profile: dict, job: dict) -> dict:
    return build_graph().invoke({"profile": profile, "job": job})


if __name__ == "__main__":
    import sys
    from src.match import find_matches
    from src.parser import parse_pdf

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.agents path/to/resume.pdf")
    profile = parse_pdf(sys.argv[1])
    job = find_matches(profile, k=1)[0]
    print(f"Top job: {job['title']} | {job['company']}\n")
    result = run_agent(profile, job)
    print("=== SKILL GAP ===")
    for k, v in result["gap"].items():
        print(f"{k}: {v}")
    print("\n=== TAILORED RESUME ===\n" + result["tailored"])
    print("\n=== COVER LETTER ===\n" + result["cover_letter"])
    print("\n=== FACT-CHECK: problems found and fixed ===")
    for i in result.get("issues", []):
        print("-", i)