import os
import tempfile

import streamlit as st

from src.agents import run_agent
from src.match import find_matches
from src.parser import parse_pdf
from src.qa import answer

st.set_page_config(page_title="Career Copilot", page_icon="🧭", layout="wide")
st.title("🧭 Career Copilot")
st.caption("Upload your resume, find matching internships, see your skill gaps, and draft a tailored application.")

# ---------- sidebar: resume upload ----------
with st.sidebar:
    st.header("1. Your resume")
    pdf = st.file_uploader("Upload a text-based PDF", type=["pdf"])
    entry_level = st.checkbox("Prefer internships / entry-level", value=True)
    analyze = st.button("Analyze resume", type="primary", disabled=pdf is None)
    st.info("Your resume text is sent to the Groq API to be analysed. Don't upload anything you wouldn't share with it.")

if analyze and pdf is not None:
    with st.spinner("Reading your resume and finding matches..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(pdf.getvalue())
            path = f.name
        try:
            st.session_state.profile = parse_pdf(path)
            st.session_state.matches = find_matches(st.session_state.profile, k=10, entry_level=entry_level)
            st.session_state.pop("result", None)
        except Exception as e:
            st.error(f"Could not process the resume: {e}")
        finally:
            os.unlink(path)

profile = st.session_state.get("profile")
matches = st.session_state.get("matches", [])

tab1, tab2, tab3 = st.tabs(["🎯 Matches", "✍️ Tailor for a job", "💬 Ask the postings"])

# ---------- tab 1: matches ----------
with tab1:
    if not profile:
        st.write("Upload your resume in the sidebar and click **Analyze resume**.")
    else:
        with st.expander("What I understood from your resume", expanded=False):
            st.write(f"**{profile.get('name', '')}**")
            st.write(profile.get("summary", ""))
            st.write("**Skills:** " + ", ".join(profile.get("skills", [])))
        st.subheader("Top matches")
        st.caption("Score = similarity between your resume and the posting (for ranking, not a probability of getting the job).")
        for i, m in enumerate(matches, 1):
            label = f"{i}. {m['title']} — {m['company'] or 'Company not listed'} — {m['location']}  |  score {m['score']}"
            with st.expander(label):
                st.write("**Your skills found in this posting:** " + (", ".join(m["matched_skills"]) or "none found"))
                st.write(m["description"][:1500] + ("..." if len(m["description"]) > 1500 else ""))

# ---------- tab 2: agent ----------
with tab2:
    if not matches:
        st.write("Analyze your resume first.")
    else:
        options = {f"{m['title']} — {m['company'] or 'Company not listed'} ({m['location']})": m for m in matches}
        choice = st.selectbox("Pick a job", list(options.keys()))
        if st.button("Generate skill gaps, resume tailoring and cover letter"):
            with st.spinner("Running the agent (4 steps)..."):
                try:
                    st.session_state.result = run_agent(profile, options[choice])
                    st.session_state.result_job = choice
                except Exception as e:
                    st.error(f"Agent failed: {e}")
        result = st.session_state.get("result")
        if result and st.session_state.get("result_job") == choice:
            gap = result["gap"]
            c1, c2 = st.columns(2)
            c1.success("**Skills you already have**\n\n" + "\n".join(f"- {s}" for s in gap.get("matching_skills", [])))
            c2.warning("**Skills to learn**\n\n" + "\n".join(f"- {s}" for s in gap.get("missing_skills", [])))
            st.subheader("Learning plan")
            for step in gap.get("learning_plan", []):
                st.write("- " + step)
            st.subheader("Tailored resume summary and bullets")
            st.text_area("Edit as needed", result["tailored"], height=260, key="t_area")
            st.subheader("Cover letter")
            st.text_area("Edit as needed", result["cover_letter"], height=300, key="c_area")
            if result.get("issues"):
                with st.expander(f"Fact-check removed {len(result['issues'])} unsupported claim(s)"):
                    for issue in result["issues"]:
                        st.write("- " + issue)
            st.download_button("Download cover letter", result["cover_letter"], file_name="cover_letter.txt")
            st.caption("⚠️ AI drafts can still overstate things. Read everything and compare it with your real resume before sending.")

# ---------- tab 3: RAG Q&A ----------
with tab3:
    st.write("Ask a question about the job postings in the database.")
    q = st.text_input("Example: What skills do machine learning internships ask for most?")
    if q:
        with st.spinner("Searching postings..."):
            try:
                r = answer(q)
                st.write(r["answer"])
                with st.expander("Postings used to answer"):
                    for d in r["sources"]:
                        st.write(f"- {d['title']} — {d['company'] or 'Company not listed'} ({d['location']})")
            except Exception as e:
                st.error(f"Could not answer: {e}")
