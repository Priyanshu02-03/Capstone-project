"""
Smart Career Navigator — Streamlit Frontend
Run:  streamlit run frontend.py
"""

import streamlit as st
import requests
import json
import time
import pandas as pd
import os

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
# Reads API_BASE from env so it works both locally and inside Docker
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="Smart Career Navigator",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def api_get(path: str):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the API server. Make sure the backend is running on http://localhost:8000"
    except Exception as e:
        return None, str(e)


def api_post(path: str, payload: dict = None, files: dict = None, timeout: int = 120):
    try:
        if files:
            r = requests.post(f"{API_BASE}{path}", files=files, timeout=timeout)
        else:
            r = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the API server. Make sure the backend is running on http://localhost:8000"
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, detail
    except Exception as e:
        return None, str(e)


def server_status():
    data, err = api_get("/health")
    return data, err


# ─────────────────────────────────────────────
# CSS — subtle professional theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar branding */
    [data-testid="stSidebar"] { background: linear-gradient(160deg, #0f2027, #203a43, #2c5364); }
    [data-testid="stSidebar"] * { color: #e8f4f8 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] p { color: #b0d4e3 !important; }

    /* Cards */
    .card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,.06);
    }
    .card-green  { border-left: 5px solid #22c55e; }
    .card-blue   { border-left: 5px solid #3b82f6; background:#1e3a5f !important; color:#ffffff !important; }
    .card-purple { border-left: 5px solid #8b5cf6; }
    .card-orange { border-left: 5px solid #f97316; }
    .card-red    { border-left: 5px solid #ef4444; }

    /* Verdict box */
    .verdict-box {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        color: #fff;
        border-radius: 12px;
        padding: 24px 28px;
        font-size: 1.05rem;
        line-height: 1.7;
        white-space: pre-wrap;
    }

    /* Agent bubbles */
    .agent-api      { background:#1e3a5f; color:#ffffff; border-left:5px solid #60a5fa; border-radius:8px; padding:14px 18px; margin:10px 0; }
    .agent-advocate { background:#14532d; color:#ffffff; border-left:5px solid #4ade80; border-radius:8px; padding:14px 18px; margin:10px 0; }
    .agent-hiring   { background:#713f12; color:#ffffff; border-left:5px solid #fbbf24; border-radius:8px; padding:14px 18px; margin:10px 0; }
    .agent-api strong, .agent-advocate strong, .agent-hiring strong { color:#ffffff !important; font-size:0.95rem; }

    /* Skill pill */
    .skill-pill {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 20px;
        padding: 3px 12px;
        margin: 3px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Status dot */
    .dot-green { height:10px; width:10px; background:#22c55e; border-radius:50%; display:inline-block; margin-right:6px; }
    .dot-red   { height:10px; width:10px; background:#ef4444; border-radius:50%; display:inline-block; margin-right:6px; }

    /* Metric tiles */
    .metric-tile {
        background:#fff;
        border:1px solid #e2e8f0;
        border-radius:10px;
        padding:16px;
        text-align:center;
    }
    .metric-tile .value { font-size:2rem; font-weight:700; color:#1e3a5f; }
    .metric-tile .label { font-size:0.8rem; color:#64748b; margin-top:4px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚀 Smart Career Navigator")
    st.markdown("*AI-powered career platform*")
    st.divider()

    page = st.selectbox(
        "Navigate to",
        [
            "🏠  Dashboard",
            "📄  Resume Evaluator",
            "💬  Career Chat (RAG)",
            "🔍  Job Search",
            "📝  Resume Feedback",
            "🗄️  Data Explorer (SQL)",
            "🛠️  AI Assistant (Function Calling)",
        ],
        index=0,
        key="nav_v2",
        label_visibility="collapsed",
    )
    st.divider()

    # Live server status
    status_data, status_err = server_status()
    if status_data:
        st.markdown('<span class="dot-green"></span> **API Server Online**', unsafe_allow_html=True)
        st.caption(f"RAG: {'✓' if status_data.get('rag_enabled') else '✗'}  |  LLM: {'✓' if status_data.get('llm_ready') else '✗'}  |  SQL: {'✓' if status_data.get('text_to_sql_ready') else '✗'}")
    else:
        st.markdown('<span class="dot-red"></span> **API Server Offline**', unsafe_allow_html=True)
        st.error("Start the server:\n`python run.py`")

    st.divider()
    st.caption("Powered by Groq · LangGraph · FAISS · FastAPI")


# ─────────────────────────────────────────────
# ① DASHBOARD
# ─────────────────────────────────────────────
if "Dashboard" in page:
    st.title("🏠 Smart Career Navigator")
    st.markdown("#### AI-powered career platform — all features in one place")
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    for col, value, label, icon in [
        (col1, "Groq LLM", "Language Model", "🤖"),
        (col2, "FAISS", "Vector Store", "🗄️"),
        (col3, "LangGraph", "Multi-Agent", "🕸️"),
        (col4, "Adzuna API", "Job Data", "💼"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-tile">
                <div style="font-size:2rem">{icon}</div>
                <div class="value" style="font-size:1.1rem">{value}</div>
                <div class="label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("### What can you do here?")

    features = [
        ("📄 Resume Evaluator", "card-blue",
         "Upload your PDF resume — the system strips PII, extracts skills, searches live job listings via Adzuna, then runs a 3-agent LangGraph debate (API Analyst, Candidate Advocate, Hiring Manager) to produce a Groq-powered final verdict."),
        ("💬 Career Chat (RAG)", "card-green",
         "Ask any career question. Answers are grounded in a FAISS knowledge base built from interview Q&A PDFs, then enriched by the Groq llama-3.3-70b LLM."),
        ("🔍 Job Search", "card-purple",
         "Enter your skills and get live Adzuna job listings — cached in PostgreSQL + FAISS for fast repeat lookups."),
        ("📝 Resume Feedback", "card-orange",
         "Paste your resume text and optionally a target job description. Receive structured AI feedback: strengths, gaps, ATS tips, and a score out of 10."),
        ("🗄️ Data Explorer", "card-red",
         "Ask questions in plain English and watch them become SQL queries. Explore the cached jobs database and get LLM-interpreted insights."),
    ]
    for title, card_class, desc in features:
        st.markdown(f"""
        <div class="card {card_class}">
            <strong>{title}</strong><br>
            <span style="color:#475569;font-size:0.92rem">{desc}</span>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ② RESUME EVALUATOR
# ─────────────────────────────────────────────
elif "Resume Evaluator" in page:
    st.title("📄 Resume Evaluator")
    st.markdown("Upload your resume PDF for a full AI-powered evaluation with multi-agent debate.")
    st.divider()

    uploaded = st.file_uploader("Upload Resume (PDF only)", type=["pdf"], label_visibility="visible")

    if uploaded:
        st.info(f"**File:** {uploaded.name}  |  **Size:** {len(uploaded.getvalue()) / 1024:.1f} KB")

    st.divider()

    if st.button("🚀 Evaluate Resume", type="primary", disabled=not uploaded):
        with st.spinner("Processing... This may take up to 60 seconds (Adzuna API + LangGraph debate + Groq verdict)"):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            data, err = api_post("/evaluate-resume", files=files, timeout=180)

        if err:
            st.error(f"**Error:** {err}")
        else:
            # ── Metrics row ──
            st.markdown("### Results")
            m1, m2, m3 = st.columns(3)
            m1.metric("Skills Detected", len(data.get("candidate_skills", [])))
            m2.metric("Job Matches", len(data.get("job_matches", [])))
            m3.metric("PII Items Removed", len(data.get("pii_removed", [])))
            st.divider()

            tab1, tab2, tab3, tab4 = st.tabs(["🎯 Final Verdict", "💼 Job Matches", "🤖 Agent Debate", "🔍 Skills & PII"])

            with tab1:
                st.markdown("#### AI Hiring Verdict")
                verdict = data.get("final_verdict", "No verdict returned.")
                st.markdown(f'<div class="verdict-box">{verdict}</div>', unsafe_allow_html=True)

            with tab2:
                jobs = data.get("job_matches", [])
                if not jobs:
                    st.info("No job matches returned. Try a resume with more technical skills.")
                else:
                    for j in jobs:
                        with st.expander(f"**{j['title']}** @ {j['company_name']}  —  {j['location']}"):
                            c1, c2 = st.columns(2)
                            with c1:
                                st.write(f"**Job ID:** `{j['job_id']}`")
                                if j.get("salary_min") or j.get("salary_max"):
                                    lo = f"${j['salary_min']:,}" if j.get("salary_min") else "N/A"
                                    hi = f"${j['salary_max']:,}" if j.get("salary_max") else "N/A"
                                    st.write(f"**Salary:** {lo} – {hi}")
                            with c2:
                                skills = j.get("required_skills", [])
                                if skills:
                                    pills = "".join(f'<span class="skill-pill">{s}</span>' for s in skills)
                                    st.markdown(f"**Required Skills:**<br>{pills}", unsafe_allow_html=True)

            with tab3:
                debate = data.get("agent_debate", [])
                if not debate:
                    st.info("No debate messages returned.")
                else:
                    agent_class = {
                        "API_Analyst": "agent-api",
                        "Candidate_Advocate": "agent-advocate",
                        "Hiring_Manager": "agent-hiring",
                    }
                    agent_icon = {
                        "API_Analyst": "📡",
                        "Candidate_Advocate": "🙋",
                        "Hiring_Manager": "🏢",
                    }
                    for msg in debate:
                        agent = msg.get("agent", "Unknown")
                        css_class = agent_class.get(agent, "agent-api")
                        icon = agent_icon.get(agent, "🤖")
                        st.markdown(
                            f'<div class="{css_class}"><strong>{icon} {agent}</strong><br>'
                            f'<span style="font-size:0.92rem;color:#ffffff">{msg["message"]}</span></div>',
                            unsafe_allow_html=True,
                        )

            with tab4:
                col_s, col_p = st.columns(2)
                with col_s:
                    st.markdown("#### Extracted Skills")
                    skills = data.get("candidate_skills", [])
                    if skills:
                        pills = "".join(f'<span class="skill-pill">{s}</span>' for s in skills)
                        st.markdown(pills, unsafe_allow_html=True)
                    else:
                        st.info("No skills detected.")
                with col_p:
                    st.markdown("#### PII Removed")
                    pii = data.get("pii_removed", [])
                    if pii:
                        for item in pii:
                            st.markdown(f"- `{item}`")
                    else:
                        st.success("No PII found in resume.")


# ─────────────────────────────────────────────
# ③ CAREER CHAT (RAG)
# ─────────────────────────────────────────────
elif "Career Chat" in page:
    st.title("💬 Career Chat")
    st.markdown("Ask any career question — answers are grounded by FAISS RAG + Groq LLM.")
    st.divider()

    # Chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Suggested questions
    st.markdown("**Suggested questions:**")
    cols = st.columns(3)
    suggestions = [
        "How should I prepare for a Python interview?",
        "What skills do I need for a data engineering role?",
        "How can I improve my resume for a remote job?",
        "What are common behavioral interview questions?",
        "How do I negotiate a salary offer?",
        "What is the difference between SQL and NoSQL?",
    ]
    for i, sug in enumerate(suggestions):
        if cols[i % 3].button(sug, key=f"sug_{i}", use_container_width=True):
            st.session_state._quick_question = sug

    st.divider()

    # Render chat history
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(entry["answer"])

    # Input
    pre_fill = st.session_state.get("_quick_question", "")
    if "_quick_question" in st.session_state:
        del st.session_state["_quick_question"]
    question = st.chat_input("Ask a career question...", key="chat_input")
    if not question and pre_fill:
        question = pre_fill

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                data, err = api_post("/api/chat", {"question": question})
            if err:
                st.error(err)
            else:
                answer = data.get("answer", "")
                st.markdown(answer)
                st.session_state.chat_history.append({"question": question, "answer": answer})

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat history", use_container_width=False):
            st.session_state.chat_history = []
            st.rerun()


# ─────────────────────────────────────────────
# ④ JOB SEARCH
# ─────────────────────────────────────────────
elif "Job Search" in page:
    st.title("🔍 Job Search")
    st.markdown("Enter your skills to find live job listings via the Adzuna API (cached in PostgreSQL + FAISS).")
    st.divider()

    with st.form("job_search_form"):
        skills_raw = st.text_input(
            "Skills (comma-separated)",
            placeholder="Python, FastAPI, Machine Learning, SQL",
        )
        location = st.text_input("Location", value="United States", placeholder="United States / remote")
        submitted = st.form_submit_button("🔍 Search Jobs", type="primary")

    if submitted:
        skills = [s.strip() for s in skills_raw.split(",") if s.strip()]
        if not skills:
            st.warning("Please enter at least one skill.")
        else:
            with st.spinner(f"Searching jobs for: {', '.join(skills)} ..."):
                data, err = api_post("/api/jobs/search", {"skills": skills, "location": location}, timeout=60)

            if err:
                st.error(f"**Error:** {err}")
            else:
                jobs = data.get("jobs", [])
                count = data.get("jobs_found", 0)
                st.success(f"Found **{count}** job(s) for skills: {', '.join(data.get('skills', skills))}")
                st.divider()

                if not jobs:
                    st.info("No jobs returned. Try different skills or check your Adzuna API credentials in .env")
                else:
                    for j in jobs:
                        with st.expander(f"**{j.get('title','N/A')}** @ {j.get('company_name','N/A')}  —  {j.get('location','N/A')}"):
                            col1, col2 = st.columns([1, 1])
                            with col1:
                                st.write(f"**Job ID:** `{j.get('job_id', 'N/A')}`")
                                lo = j.get("salary_min")
                                hi = j.get("salary_max")
                                if lo or hi:
                                    st.write(f"**Salary:** ${lo:,} – ${hi:,}" if lo and hi else f"**Salary:** {lo or hi}")
                                else:
                                    st.write("**Salary:** Not disclosed")
                            with col2:
                                req = j.get("required_skills", [])
                                if req:
                                    pills = "".join(f'<span class="skill-pill">{s}</span>' for s in req)
                                    st.markdown(f"**Skills Required:**<br>{pills}", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ⑤ RESUME FEEDBACK
# ─────────────────────────────────────────────
elif "Resume Feedback" in page:
    st.title("📝 Resume Feedback")
    st.markdown("Get structured AI feedback on your resume — strengths, gaps, ATS tips, and a score out of 10.")
    st.divider()

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("#### Resume Text")
        resume_text = st.text_area(
            "Paste your resume here",
            height=350,
            placeholder="Paste your full resume text here...\n\nExample:\nJohn Doe\nSoftware Engineer with 5 years experience in Python, FastAPI, AWS...",
            label_visibility="collapsed",
        )

    with col_right:
        st.markdown("#### Target Job Description *(optional)*")
        job_desc = st.text_area(
            "Job description",
            height=350,
            placeholder="Paste the job description you're targeting (optional but recommended)...",
            label_visibility="collapsed",
        )

    st.divider()

    if st.button("📝 Get AI Feedback", type="primary"):
        if not resume_text.strip():
            st.warning("Please paste your resume text first.")
        else:
            with st.spinner("Analysing with Groq LLM..."):
                data, err = api_post(
                    "/api/resume/feedback",
                    {"resume_text": resume_text, "job_description": job_desc},
                    timeout=60,
                )

            if err:
                st.error(f"**Error:** {err}")
            else:
                st.markdown("### AI Feedback")
                feedback = data.get("feedback", "No feedback returned.")
                st.markdown(
                    f'<div style="background:#1e3a5f;color:#ffffff;border-left:5px solid #3b82f6;'
                    f'border-radius:12px;padding:22px 26px;white-space:pre-wrap;'
                    f'font-size:0.94rem;line-height:1.8">{feedback}</div>',
                    unsafe_allow_html=True,
                )

                # Download button
                st.download_button(
                    "⬇️ Download Feedback",
                    data=feedback,
                    file_name="resume_feedback.txt",
                    mime="text/plain",
                )


# ─────────────────────────────────────────────
# ⑥ DATA EXPLORER (TEXT-TO-SQL)
# ─────────────────────────────────────────────
elif "AI Assistant" in page:
    st.title("🛠️ AI Assistant (Function Calling)")
    st.markdown("The LLM **automatically decides** which tool to call based on your question — no manual navigation needed.")
    st.divider()

    st.markdown("**What can you ask?**")
    st.markdown("""
    | Example Question | Tool Called |
    |---|---|
    | *Find me Python jobs in London* | `search_jobs` |
    | *Analyse this resume: [paste text]* | `analyze_resume` |
    | *How do I prepare for a system design interview?* | `get_career_advice` |
    | *How many jobs are in the database?* | `query_database` |
    """)
    st.divider()

    if "fc_history" not in st.session_state:
        st.session_state.fc_history = []

    for entry in st.session_state.fc_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant", avatar="🛠️"):
            if entry.get("tool_calls"):
                for tc in entry["tool_calls"]:
                    st.markdown(
                        f'<div style="background:#1e3a5f;color:#fff;border-left:4px solid #60a5fa;'
                        f'border-radius:6px;padding:8px 14px;margin:6px 0;font-size:0.85rem">'
                        f'<strong>Tool called:</strong> <code style="color:#93c5fd">{tc["name"]}</code> '
                        f'with <code style="color:#93c5fd">{tc["args"]}</code></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown(entry["answer"])

    question = st.chat_input("Ask anything — the AI picks the right tool automatically...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🛠️"):
            with st.spinner("AI is thinking and calling tools..."):
                data, err = api_post("/api/function-call", {"message": question}, timeout=90)
            if err:
                st.error(err)
            else:
                tool_calls = data.get("tool_calls", [])
                answer     = data.get("answer", "No answer returned.")
                if tool_calls:
                    for tc in tool_calls:
                        st.markdown(
                            f'<div style="background:#1e3a5f;color:#fff;border-left:4px solid #60a5fa;'
                            f'border-radius:6px;padding:8px 14px;margin:6px 0;font-size:0.85rem">'
                            f'<strong>Tool called:</strong> <code style="color:#93c5fd">{tc["name"]}</code> '
                            f'with <code style="color:#93c5fd">{tc["args"]}</code></div>',
                            unsafe_allow_html=True,
                        )
                st.markdown(answer)
                st.session_state.fc_history.append({"question": question, "answer": answer, "tool_calls": tool_calls})

    if st.session_state.fc_history:
        if st.button("🗑️ Clear history", key="clear_fc"):
            st.session_state.fc_history = []
            st.rerun()


elif "Data Explorer" in page:
    st.title("🗄️ Data Explorer (Text-to-SQL)")
    st.markdown("Ask questions in plain English about the cached jobs database. Powered by Groq LLM → PostgreSQL.")
    st.divider()

    st.markdown("**Database:** `career_navigator.cached_jobs`")
    with st.expander("📋 View Schema"):
        st.code("""
Table: cached_jobs
─────────────────────────────────────────
id              SERIAL PRIMARY KEY
job_id          VARCHAR UNIQUE NOT NULL
title           VARCHAR
company_name    VARCHAR
location        VARCHAR
salary_min      INTEGER
salary_max      INTEGER
required_skills JSON          (list of skill strings)
description     TEXT
created_at      TIMESTAMP
        """, language="sql")

    st.divider()

    # Suggested queries
    st.markdown("**Example questions:**")
    example_cols = st.columns(2)
    examples = [
        "How many jobs are in the database?",
        "Show me the top 5 highest paying jobs",
        "What companies have the most job listings?",
        "List all Python jobs in New York",
        "What is the average salary for data science jobs?",
        "Show jobs posted in the last 7 days",
    ]
    for i, ex in enumerate(examples):
        if example_cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state._sql_question = ex

    st.divider()

    tab_raw, tab_insight = st.tabs(["⚡ Raw SQL + Results", "💡 AI Insights"])

    with tab_raw:
        pre = st.session_state.get("_sql_question", "")
        if "_sql_question" in st.session_state:
            del st.session_state["_sql_question"]
        question_raw = st.text_input(
            "Ask a question about the jobs data",
            value=pre,
            placeholder="How many jobs are cached?",
            key="sql_raw_input",
        )
        if st.button("⚡ Run Query", type="primary", key="run_sql"):
            if not question_raw.strip():
                st.warning("Enter a question first.")
            else:
                with st.spinner("Converting to SQL and executing..."):
                    data, err = api_post("/api/sql/query", {"question": question_raw}, timeout=60)

                if err:
                    st.error(f"**Error:** {err}")
                else:
                    if data.get("error"):
                        st.error(f"**SQL Error:** {data['error']}")

                    st.markdown("#### Generated SQL")
                    st.code(data.get("generated_sql", ""), language="sql")

                    results = data.get("results", [])
                    row_count = data.get("row_count", 0)
                    st.markdown(f"#### Results — {row_count} row(s)")

                    if results:
                        df = pd.DataFrame(results)
                        st.dataframe(df, use_container_width=True)
                        st.download_button(
                            "⬇️ Download as CSV",
                            data=df.to_csv(index=False),
                            file_name="query_results.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("No rows returned.")

    with tab_insight:
        question_insight = st.text_input(
            "Ask for an insight",
            placeholder="What trends do you see in the job market?",
            key="sql_insight_input",
        )
        if st.button("💡 Get Insight", type="primary", key="run_insight"):
            if not question_insight.strip():
                st.warning("Enter a question first.")
            else:
                with st.spinner("Running query + generating LLM insight..."):
                    data, err = api_post("/api/sql/insights", {"question": question_insight}, timeout=90)

                if err:
                    st.error(f"**Error:** {err}")
                else:
                    insight = data.get("insight", "No insight returned.")
                    st.markdown("#### AI-Generated Insight")
                    st.markdown(f'<div class="verdict-box">{insight}</div>', unsafe_allow_html=True)
