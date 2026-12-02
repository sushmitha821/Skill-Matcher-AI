import streamlit as st
import re
import io
import html

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db   # our database file (db.py)

db.init_db()   # creates the tables the first time the app runs


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SkillMatch AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "user" not in st.session_state:
    st.session_state.user = None   # nobody is logged in yet


def go_to(page):
    st.session_state.page = page


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: Inter, sans-serif;
}

.stApp {
    background: #050505;
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 3.5rem;
}

.block-container {
    padding-top: 3.5rem !important;
    max-width: 1250px;
}

div[data-testid="stHorizontalBlock"] {
    align-items: center;
}

#MainMenu, footer {
    visibility: hidden;
}

.nav-logo {
    color: white;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 3px;
    line-height: 1.2;
    white-space: nowrap;
}

.nav-logo span {
    color: #ff7029;
}

.hero {
    min-height: 380px;
    display: flex;
    align-items: center;
    padding: 10px 15px 20px;
}

.hero h1 {
    color: white;
    font-size: clamp(28px, 3.5vw, 46px);
    line-height: 1.08;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero h2 {
    color: #ff762d;
    font-size: 22px;
    font-weight: 600;
    margin-top: 0;
}

.hero p {
    color: #bdbdbd;
    font-size: 15px;
    line-height: 1.8;
    max-width: 490px;
}

.orange {
    color: #ff762d;
}

.section-title {
    color: white;
    font-size: 32px;
    font-weight: 700;
    text-align: center;
    margin: 65px 0 10px;
}

.section-subtitle {
    color: #999;
    text-align: center;
    margin-bottom: 35px;
}

.feature-card {
    background: #111;
    border: 1px solid #292929;
    border-radius: 15px;
    padding: 25px;
    min-height: 170px;
}

.feature-card h3 {
    color: #ff762d;
}

.feature-card p {
    color: #aaa;
    font-size: 14px;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid #292929;
    margin-top: 75px;
    padding: 25px 0;
    color: #888;
    font-size: 13px;
}

.stButton > button {
    border-radius: 30px !important;
    border: 1px solid #ff762d !important;
    background: transparent !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    min-height: 40px !important;
    padding: 6px 20px !important;
}

.stButton > button:hover {
    background: #ff762d !important;
    color: black !important;
}

div[data-testid="stTextArea"] textarea {
    background: #151515;
    color: white;
    border: 1px solid #444;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background: #151515;
    border: 1px dashed #ff762d;
    border-radius: 12px;
    padding: 15px;
}

.result-card {
    background: #151515;
    border: 1px solid #ff762d;
    border-radius: 15px;
    padding: 22px;
    text-align: center;
}

.result-card h1 {
    color: #ff762d;
}

.result-card p {
    color: #aaa;
}

.skill {
    display: inline-block;
    background: #173b2d;
    color: #8af0b5;
    border-radius: 20px;
    padding: 8px 13px;
    margin: 5px;
    font-size: 13px;
}

.missing {
    display: inline-block;
    background: #462020;
    color: #ffaaaa;
    border-radius: 20px;
    padding: 8px 13px;
    margin: 5px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- NAVIGATION ----------------

nav1, nav2, nav3, nav4, nav5 = st.columns(
    [3.6, 1, 1.2, 1, 1]
)

with nav1:
    st.markdown(
        '<div class="nav-logo">◉ SKILLMATCH <span>AI</span></div>',
        unsafe_allow_html=True
    )

with nav2:
    if st.button("Home", use_container_width=True):
        go_to("Home")

with nav3:
    if st.button("Contact Us", use_container_width=True):
        go_to("Contact")

with nav4:
    if st.button("History", use_container_width=True):
        go_to("History")

with nav5:
    if st.session_state.user:
        if st.button("Logout", use_container_width=True):
            st.session_state.user = None
            go_to("Home")
            st.rerun()
    else:
        if st.button("Login", use_container_width=True):
            go_to("Login")

if st.session_state.user:
    st.caption(f"Logged in as {st.session_state.user['email']}")

st.markdown(
    '<hr style="border-color:#292929; margin-top:0.5rem; margin-bottom:1rem;">',
    unsafe_allow_html=True
)


# ---------------- HOME LANDING PAGE ----------------

if st.session_state.page == "Home":

    left, right = st.columns([1, 1.15], gap="large")

    with left:

        st.markdown("""
        <div class="hero">
          <div>
            <h1>AI Resume<br>Analyzer</h1>
            <h2>Build Your Future.</h2>
            <p>
            Discover your professional potential with SkillMatch AI.
            Analyze your resume, compare job descriptions,
            identify missing skills and move closer to your dream career.
            </p>
          </div>
        </div>
        """, unsafe_allow_html=True)

        b1, b2 = st.columns(2)

        with b1:
            if st.button("GET STARTED →", use_container_width=True):
                if st.session_state.user:
                    go_to("Analyzer")
                else:
                    go_to("Login")
                st.rerun()

    with right:
        st.markdown('<div style="padding-top:10px"></div>', unsafe_allow_html=True)
        st.image("insideimg.jpeg", use_container_width=True)

    st.markdown("""
    <div class="section-title">Why SkillMatch AI?</div>
    <div class="section-subtitle">
    Everything you need to understand your resume and job compatibility.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    features = [
        ("01", "Resume Analysis",
         "Upload your resume and extract useful information automatically."),
        ("02", "Skill Matching",
         "Find matching and missing skills from your target job description."),
        ("03", "Smart Suggestions",
         "Discover ways to improve your resume and align it with job requirements.")
    ]

    for col, feature in zip([c1, c2, c3], features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <h3>{feature[0]} — {feature[1]}</h3>
                <p>{feature[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        SKILLMATCH AI   |  
        Privacy   |  
        Contact   |  
        About
        <br><br>
        © 2026 SkillMatch AI. All rights reserved.
    </div>
    """, unsafe_allow_html=True)


# ---------------- ANALYZER PAGE ----------------

elif st.session_state.page == "Analyzer":

    if not st.session_state.user:
        st.session_state.notice = "Please log in to use the analyzer."
        go_to("Login")
        st.rerun()

    st.markdown(
        '<h1 style="color:#ff762d">Resume Analyzer</h1>',
        unsafe_allow_html=True
    )

    st.write("Upload your resume and paste your target job description.")

    col1, col2 = st.columns(2)

    with col1:
        uploaded = st.file_uploader(
            "Upload your resume PDF",
            type=["pdf"]
        )

        resume_input = st.text_area(
            "Or paste resume text",
            height=230
        )

    with col2:
        jd_input = st.text_area(
            "Paste job description",
            height=310
        )

    st.write("")
    _, btn_col, _ = st.columns([1.4, 1.2, 1.4])
    with btn_col:
        analyze_clicked = st.button("ANALYZE MY RESUME →", use_container_width=True)

    if analyze_clicked:

        resume = resume_input

        if uploaded:
            with st.spinner("Reading resume..."):
                reader = PdfReader(io.BytesIO(uploaded.getvalue()))
                resume = " ".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

        if not resume.strip() or not jd_input.strip():
            st.error("Please provide both resume and job description.")

        else:

            skills = [
                "python", "java", "sql", "html", "css",
                "javascript", "react", "node.js", "flask",
                "django", "machine learning", "deep learning",
                "nlp", "pandas", "numpy", "aws", "docker",
                "git", "github", "mysql", "mongodb",
                "communication", "teamwork", "problem solving"
            ]

            def detect(text):
                found = []
                for skill in skills:
                    pattern = (
                        r"(?<![a-z0-9+#])" +
                        re.escape(skill) +
                        r"(?![a-z0-9+#])"
                    )
                    if re.search(pattern, text.lower()):
                        found.append(skill)
                return found

            with st.spinner("Analyzing your resume..."):

                resume_skills = detect(resume)
                jd_skills = detect(jd_input)

                matched = sorted(
                    set(resume_skills) & set(jd_skills)
                )

                missing = sorted(
                    set(jd_skills) - set(resume_skills)
                )

                vectors = TfidfVectorizer(
                    stop_words="english"
                ).fit_transform([
                    resume.lower(),
                    jd_input.lower()
                ])

                similarity = (
                    cosine_similarity(vectors[0], vectors[1])[0][0]
                    * 100
                )

                skill_score = (
                    len(matched) / len(jd_skills) * 100
                    if jd_skills else 0
                )

                overall = (
                    0.6 * skill_score
                    + 0.4 * min(similarity * 2, 100)
                    if jd_skills else min(similarity * 2, 100)
                )

            st.markdown("---")
            st.markdown("## Your Analysis Results")

            a, b, c = st.columns(3)

            with a:
                st.markdown(f"""
                <div class="result-card">
                    <p>Overall Match</p>
                    <h1>{overall:.0f}%</h1>
                </div>
                """, unsafe_allow_html=True)

            with b:
                st.markdown(f"""
                <div class="result-card">
                    <p>Skill Match</p>
                    <h1>{skill_score:.0f}%</h1>
                </div>
                """, unsafe_allow_html=True)

            with c:
                st.markdown(f"""
                <div class="result-card">
                    <p>Text Similarity</p>
                    <h1>{similarity:.0f}%</h1>
                </div>
                """, unsafe_allow_html=True)

            progress_val = max(0.0, min(1.0, float(overall / 100)))
            st.progress(progress_val)

            # ---- save the result to the database (only if logged in) ----
            if st.session_state.user:
                db.save_analysis(
                    st.session_state.user["id"],
                    overall, skill_score, similarity, matched, missing
                )
                st.success("Saved to your history ✅")
            else:
                st.info("Log in to save your results to your history.")

            x, y = st.columns(2)

            with x:
                st.markdown("### ✅ Matched Skills")
                for skill in matched:
                    st.markdown(
                        f'<span class="skill">{html.escape(skill)}</span>',
                        unsafe_allow_html=True
                    )

                if not matched:
                    st.write("No matching skills detected.")

            with y:
                st.markdown("### ⚠️ Missing Skills")
                for skill in missing:
                    st.markdown(
                        f'<span class="missing">{html.escape(skill)}</span>',
                        unsafe_allow_html=True
                    )

                if not missing:
                    st.write("No missing skills detected.")

            report = f"""
SKILLMATCH AI REPORT

Overall match: {overall:.2f}%
Skill match: {skill_score:.2f}%
Text similarity: {similarity:.2f}%

Matched skills:
{', '.join(matched)}

Missing skills:
{', '.join(missing)}

Scores are estimates, not guaranteed ATS scores.
"""

            st.download_button(
                "Download Analysis Report",
                report,
                file_name="resume_report.txt"
            )

            st.info(
                "Only add missing skills to your resume if you genuinely possess them. "
                "The scores are estimates based on keyword detection and TF-IDF similarity."
            )


# ---------------- HISTORY PAGE ----------------

elif st.session_state.page == "History":

    st.markdown(
        '<h1 style="color:#ff762d">My Analysis History</h1>',
        unsafe_allow_html=True
    )

    if not st.session_state.user:
        st.warning("Please log in to see your history.")
        if st.button("GO TO LOGIN →"):
            go_to("Login")
            st.rerun()
    else:
        rows = db.get_history(st.session_state.user["id"])

        if not rows:
            st.write("No analyses saved yet. Run one from the Analyzer page.")

        for created, overall, skill, sim, matched, missing in rows:
            st.markdown(f"""
            <div class="feature-card" style="margin-bottom:15px">
              <h3>{created} — Overall {overall:.0f}%</h3>
              <p>Skill match: {skill:.0f}% | Text similarity: {sim:.0f}%<br>
              ✅ {html.escape(matched) or 'none'}<br>
              ⚠️ {html.escape(missing) or 'none'}</p>
            </div>
            """, unsafe_allow_html=True)


# ---------------- CONTACT PAGE ----------------

elif st.session_state.page == "Contact":

    st.markdown(
        '<h1 style="color:#ff762d">Contact Us</h1>',
        unsafe_allow_html=True
    )

    st.write("Have questions or feedback? Send us a message.")

    name = st.text_input("Your Name")
    email = st.text_input("Your Email")
    message = st.text_area("Your Message")

    if st.button("SUBMIT MESSAGE"):
        if name and email and message:
            db.save_message(name, email, message)
            st.success("Thank you! Your message has been saved.")
        else:
            st.warning("Please complete all fields.")


# ---------------- LOGIN PAGE ----------------

elif st.session_state.page == "Login":

    st.markdown(
        '<h1 style="color:#ff762d">Login</h1>',
        unsafe_allow_html=True
    )

    if st.session_state.get("notice"):
        st.info(st.session_state.notice)
        st.session_state.notice = None

    email = st.text_input("Email Address", key="login_email")
    password = st.text_input("Password", type="password", key="login_password")

    if st.button("LOGIN"):
        user = db.check_login(email, password)
        if user:
            st.session_state.user = user
            go_to("Analyzer")
            st.rerun()
        else:
            st.error("Wrong email or password.")

    st.write("")
    st.write("Don't have an account?")
    if st.button("REGISTER HERE →"):
        go_to("Register")
        st.rerun()


# ---------------- REGISTER PAGE ----------------

elif st.session_state.page == "Register":

    st.markdown(
        '<h1 style="color:#ff762d">Register</h1>',
        unsafe_allow_html=True
    )

    email = st.text_input("Email Address", key="reg_email")
    password = st.text_input("Password", type="password", key="reg_password")
    confirm = st.text_input("Confirm Password", type="password", key="reg_confirm")

    if st.button("CREATE ACCOUNT"):
        if not email or not password:
            st.warning("Please fill in all fields.")
        elif len(password) < 6:
            st.warning("Password must be at least 6 characters.")
        elif password != confirm:
            st.error("Passwords do not match.")
        else:
            ok, msg = db.create_user(email, password)
            if ok:
                st.session_state.notice = msg
                go_to("Login")
                st.rerun()
            else:
                st.error(msg)

    st.write("")
    st.write("Already have an account?")
    if st.button("LOGIN HERE →"):
        go_to("Login")
        st.rerun()