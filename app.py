import streamlit as st
import PyPDF2
import pandas as pd
import re
import plotly.express as px
import base64

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="AI Resume Screening", layout="wide")

# -----------------------------
# PREMIUM UI
# -----------------------------
st.markdown("""
<style>

/* BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a, #1e293b);
    color: #e2e8f0;
    font-family: 'Segoe UI', sans-serif;
}

/* HEADER */
.header {
    background: linear-gradient(90deg,#3b82f6,#8b5cf6);
    padding:20px;
    border-radius:14px;
    text-align:center;
    font-size:34px;
    font-weight:700;
    color:white;
    margin-bottom:25px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
}

/* CARD */
.card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(14px);
    border-radius:16px;
    padding:18px;
    margin-bottom:15px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.4);
    transition: all 0.3s ease;
}

.card:hover {
    transform: translateY(-6px) scale(1.02);
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg,#3b82f6,#8b5cf6);
    color:white;
    border-radius:10px;
    height:45px;
    font-size:16px;
    border:none;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #020617;
}

/* CHAT */
.chat-user {
    background: #3b82f6;
    padding:10px;
    border-radius:10px;
    margin:5px;
    text-align:right;
}

.chat-ai {
    background: #8b5cf6;
    padding:10px;
    border-radius:10px;
    margin:5px;
    text-align:left;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header">🚀 AI Resume Screening Platform</div>', unsafe_allow_html=True)

st.markdown("<p style='text-align:center;color:#94a3b8;margin-top:-10px;'>AI-powered recruitment intelligence dashboard</p>", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.title("⚙️ Controls")

    role = st.selectbox("Select Job Role",
                        ["Data Analyst","Developer","HR"])

    jd_dict = {
        "Data Analyst":"python sql excel power bi machine learning data analysis",
        "Developer":"java c++ javascript html css",
        "HR":"recruitment hr payroll talent acquisition"
    }

    job_description = jd_dict[role]

    uploaded_files = st.file_uploader(
        "Upload Resumes",
        type=["pdf"],
        accept_multiple_files=True
    )

# -----------------------------
# FUNCTIONS
# -----------------------------
def extract_text(file):
    file.seek(0)
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text

def clean_text(text):
    return re.sub(r'[^\w\s]', '', text.lower())

skills_list = [
    "python","sql","excel","machine learning","power bi",
    "java","c++","javascript","html","css","recruitment","hr"
]

def extract_skills(text):
    return [s for s in skills_list if s in text]

def display_pdf(file):
    file.seek(0)
    base64_pdf = base64.b64encode(file.read()).decode('utf-8')
    st.markdown(f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600"></iframe>', unsafe_allow_html=True)

# -----------------------------
# CHATBOT
# -----------------------------
def advanced_chatbot(query, results, job_description):
    query = query.lower()
    top = results.iloc[0]
    worst = results.iloc[-1]

    if "best" in query:
        return f"🏆 Best candidate is {top['Resume']} with score {round(top['Final Score'],2)}."
    elif "skills" in query:
        return f"Top candidate skills: {top['Skills']}"
    elif "reject" in query or "why" in query:
        return f"{worst['Resume']} was rejected due to low score and missing skills."
    elif "compare" in query:
        return f"{top['Resume']} significantly outperforms others."
    elif "summary" in query:
        return f"{top['Resume']} is the most suitable candidate."
    else:
        return "Try: best candidate, skills, rejection reason, summary."

# -----------------------------
# SESSION STATE
# -----------------------------
if "results" not in st.session_state:
    st.session_state.results = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# ANALYZE
# -----------------------------
if st.button("🚀 Analyze Resumes"):

    resumes, names, skill_results = [], [], []

    for file in uploaded_files:
        text = clean_text(extract_text(file))
        skills = extract_skills(text)

        resumes.append(text)
        names.append(file.name)
        skill_results.append(", ".join(skills))

    docs = [job_description] + resumes

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(docs)

    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    jd_skills = extract_skills(job_description)

    skill_match = []
    for skills in skill_results:
        cand = skills.split(", ") if skills else []
        match = len(set(cand)&set(jd_skills)) / len(jd_skills)
        skill_match.append(match)

    results = pd.DataFrame({
        "Resume": names,
        "Score": scores,
        "Skill Match": skill_match,
        "Skills": skill_results
    })

    results["Final Score"] = 0.7*results["Score"] + 0.3*results["Skill Match"]
    results = results.sort_values(by="Final Score", ascending=False)

    st.session_state.results = results
    st.session_state.files = uploaded_files

# -----------------------------
# DISPLAY
# -----------------------------
if st.session_state.results is not None:

    results = st.session_state.results
    uploaded_files = st.session_state.files

    # TOP BANNER
    top = results.iloc[0]
    st.markdown(f"""
    <div style="
    background: linear-gradient(90deg,#22c55e,#16a34a);
    padding:15px;border-radius:12px;margin-bottom:20px;
    text-align:center;font-size:18px;font-weight:bold;color:white;">
    🏆 Top Candidate: {top['Resume']} | Score: {round(top['Final Score'],2)}
    </div>
    """, unsafe_allow_html=True)

    # CARDS
    st.subheader("🏆 Top Candidates")
    for _, row in results.head(3).iterrows():
        st.markdown(f"""
        <div class="card">
        <b>{row['Resume']}</b><br>
        Score: {round(row['Final Score'],2)}<br>
        Skills: {row['Skills']}
        </div>
        """, unsafe_allow_html=True)

    # FILTER + TABLE
    col1, col2 = st.columns([2,1])

    with col1:
        st.subheader("📊 Ranking")
        min_score = st.slider("Minimum Score", 0.0, 1.0, 0.3)
        filtered = results[results["Final Score"] >= min_score]
        st.dataframe(filtered)

    with col2:
        st.subheader("📈 Score Meter")
        score = int(top["Final Score"] * 100)
        st.markdown(f"""
        <div style="
        width:120px;height:120px;border-radius:50%;
        background:conic-gradient(#3b82f6 {score}%, #334155 0%);
        display:flex;align-items:center;justify-content:center;
        margin:auto;font-size:20px;font-weight:bold;">
        {score}%
        </div>
        """, unsafe_allow_html=True)

    # PREVIEW
    st.subheader("📄 Resume Preview")
    selected = st.selectbox("Select Resume", results["Resume"])

    for file in uploaded_files:
        if file.name == selected:
            display_pdf(file)

    # CHART
    st.subheader("📊 Score Visualization")
    fig = px.bar(results, x="Final Score", y="Resume", orientation="h")
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig)

    # CHAT
    st.subheader("🤖 AI Recruiter Assistant")

    query = st.text_input("Ask something...")

    if query:
        response = advanced_chatbot(query, results, job_description)
        st.session_state.chat_history.append(("You", query))
        st.session_state.chat_history.append(("AI", response))

    for role, msg in st.session_state.chat_history:
        if role == "You":
            st.markdown(f"<div class='chat-user'>🧑 {msg}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-ai'>🤖 {msg}</div>", unsafe_allow_html=True)

else:
    st.info("Upload resumes and click Analyze to start.")

st.caption("AI Resume Screening System • Built with ❤️")