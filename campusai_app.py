


import os, re, sqlite3, uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# Use the app directory so this works locally and on Streamlit Community Cloud.
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "campusai_expo.db"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Read the Gemini key from an environment variable or Streamlit deployment secrets.
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
if not API_KEY:
    try:
        API_KEY = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        API_KEY = ""

st.set_page_config(
    page_title="CampusAI | Student Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root { --bg:#070b18; --panel:rgba(18,27,52,.78); --line:rgba(151,171,224,.16);
        --muted:#9aa9c8; --text:#eef3ff; --violet:#8b5cf6; --cyan:#38d8ef; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--text); }
.stApp { background:
 radial-gradient(ellipse at 15% 5%, rgba(92,70,190,.22), transparent 34%),
 radial-gradient(ellipse at 90% 15%, rgba(24,177,209,.13), transparent 30%),
 linear-gradient(145deg,#070b18 0%,#0a1022 55%,#080d1b 100%); }
[data-testid="stHeader"] { background:rgba(7,11,24,.35); }
.block-container { padding-top:1.4rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
.hero {
 padding:30px 34px; border-radius:25px; border:1px solid rgba(157,139,255,.28);
 background:linear-gradient(115deg,rgba(107,73,220,.30),rgba(24,167,202,.13)),
            linear-gradient(145deg,rgba(26,35,72,.94),rgba(13,23,45,.92));
 box-shadow:0 22px 65px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.10);
 position:relative; overflow:hidden; transform:translateZ(0);
}
.hero:after { content:""; position:absolute; width:260px;height:260px;right:-70px;top:-120px;
 border-radius:50%;background:radial-gradient(circle,rgba(56,216,239,.24),transparent 68%); }
.eyebrow { color:#b8a8ff; font-size:.72rem; font-weight:700; letter-spacing:.20em; text-transform:uppercase; }
.hero h1 { font-size:2.25rem; margin:.45rem 0 .35rem; color:#fff; }
.hero p { color:#c0cce5; margin:0; font-size:1rem; }
.glass {
 background:linear-gradient(145deg,rgba(23,34,65,.86),rgba(13,22,43,.86));
 border:1px solid var(--line); border-radius:20px; padding:19px 21px;
 box-shadow:0 15px 35px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.045);
}
.metric-label { color:#9eaccb; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; }
.metric-value { font-family:'Space Grotesk'; font-size:2rem; font-weight:700; color:#f4f7ff; margin-top:4px; }
.metric-note { color:#8e9cbb; font-size:.78rem; }
.section-kicker { color:#9eafff; font-size:.72rem; font-weight:700; letter-spacing:.18em; text-transform:uppercase; }
div[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1429,#080e1e); border-right:1px solid var(--line); }
div[data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
div.stButton > button, div.stDownloadButton > button {
 border:1px solid rgba(151,171,224,.22); border-radius:12px; color:#f3f5ff;
 background:linear-gradient(110deg,rgba(119,82,235,.92),rgba(37,164,198,.88));
 font-weight:700; transition:all .2s ease; box-shadow:0 8px 22px rgba(80,70,180,.20);
}
div.stButton > button:hover { transform:translateY(-2px); border-color:rgba(100,225,245,.65); box-shadow:0 12px 28px rgba(50,160,220,.20); }
.stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
 background:rgba(10,17,35,.92) !important; color:#eef3ff !important; border-color:rgba(151,171,224,.24) !important; border-radius:12px !important;
}
[data-testid="stChatMessage"] { background:rgba(19,30,57,.78); border:1px solid rgba(151,171,224,.13); border-radius:17px; padding:14px 16px; }
[data-testid="stChatInput"] { background:rgba(13,22,43,.94); border:1px solid rgba(120,144,210,.25); border-radius:16px; }
div[data-testid="stAlert"] { border-radius:14px; }
hr { border-color:rgba(151,171,224,.14); }
.small-muted { color:#9aa9c8; font-size:.84rem; }
.pill { display:inline-block; padding:5px 10px; border:1px solid rgba(56,216,239,.25); border-radius:99px; color:#8feafa; background:rgba(56,216,239,.07); font-size:.72rem; font-weight:700; }
.source-card { padding:12px 14px; border-radius:13px; border:1px solid rgba(151,171,224,.15); background:rgba(8,15,32,.55); margin:8px 0; }
</style>
""", unsafe_allow_html=True)

# ---------- Database ----------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS faq(
          id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL,
          question TEXT NOT NULL, answer TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversations(
          conversation_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, title TEXT
        );
        CREATE TABLE IF NOT EXISTS messages(
          id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
          role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
          FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id)
        );
        CREATE TABLE IF NOT EXISTS escalations(
          id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, query TEXT NOT NULL,
          category TEXT NOT NULL, reason TEXT NOT NULL, status TEXT DEFAULT 'Pending',
          reviewer_note TEXT DEFAULT '', created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS approvals(
          id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, request TEXT NOT NULL,
          status TEXT DEFAULT 'Pending', reviewer_note TEXT DEFAULT '', created_at TEXT NOT NULL
        );
        """)
        count = c.execute("SELECT COUNT(*) FROM faq").fetchone()[0]
        if count == 0:
            rows = [
             ("Examinations","How do I apply for revaluation?","Check the official examination notification, confirm the application deadline, complete the prescribed revaluation form, and follow the payment instructions published by the examination section. Verify the current process with the examination office."),
             ("Scholarships","Where can I get scholarship information?","Check the official college scholarship office and the relevant government scholarship portals. Confirm eligibility, required documents, application dates, and renewal conditions from the current official notification."),
             ("Attendance","What is the attendance requirement?","Attendance requirements depend on the institution's current academic regulations. Check the latest academic handbook or contact your department office for the applicable minimum and any approved condonation process."),
             ("Library","What are the library facilities?","The college library can provide access to textbooks, reference materials, reading spaces, and digital learning resources. Check the library notice or contact library staff for current timings and borrowing rules."),
             ("Admissions","How can I get admission information?","For admission eligibility, required documents, fees, and important dates, consult the official admissions office and the latest admission notification."),
             ("Student Services","How do I contact student support?","Contact the relevant department office or student support desk. Include your programme, semester, and a clear description of the issue when requesting assistance."),
             ("Examinations","How can I get my examination timetable?","Check the official examination section notice board or student portal for the latest timetable. Confirm any revisions before the examination date."),
             ("Fees","Where can I find fee payment details?","Use only the official college fee portal or accounts office instructions. Verify the amount, due date, and payment reference before making a payment."),
             ("Electives","How can I request an elective subject change?","Elective changes usually require department approval and depend on published deadlines and seat availability. Contact your department coordinator and submit the prescribed request. This prototype can record a simulated approval request only.")
            ]
            now = datetime.now().isoformat(timespec="seconds")
            c.executemany("INSERT INTO faq(category,question,answer,updated_at) VALUES(?,?,?,?)",
                          [(a,b,d,now) for a,b,d in rows])

init_db()

# ---------- Retrieval ----------
def get_faqs():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM faq ORDER BY category, id").fetchall()]

MIN_RETRIEVAL_SCORE = 0.14

# Curated vocabulary helps TF-IDF match common student wording to the right FAQ.
FAQ_HINTS = {
    "Examinations": "revaluation reevaluation rechecking recheck answer script paper valuation retotalling photocopy exam examination timetable schedule date sheet",
    "Scholarships": "scholarship scholarships financial aid student grant ssp stipend fee support government scheme",
    "Attendance": "attendance requirement minimum percentage shortage absent condonation",
    "Library": "library facilities timings books borrowing reading room digital resources",
    "Admissions": "admission admissions enrollment eligibility application documents",
    "Student Services": "student support helpdesk contact department office assistance",
    "Fees": "fee fees payment tuition accounts dues receipt",
    "Electives": "elective electives subject change course selection option department approval",
}

def retrieve(query, top_k=3):
    """Retrieve FAQ evidence using question/category-focused TF-IDF similarity."""
    rows = get_faqs()
    if not rows:
        return []
    corpus = []
    for row in rows:
        hints = FAQ_HINTS.get(row["category"], "")
        # Excluding full answers prevents generic repeated words from distorting ranking.
        corpus.append(f"{row['category']} {row['question']} {hints}")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", sublinear_tf=True,
        strip_accents="unicode", lowercase=True
    )
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = scores.argsort()[::-1][:top_k]
    return [{**rows[i], "score": float(scores[i])} for i in order]

def is_greeting(q):
    text = re.sub(r"[^a-z ]+", " ", q.lower()).strip()
    return text in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "how are you", "thanks", "thank you"}

def is_sensitive(q):
    """Escalate personal student-record requests; keep general policy FAQs answerable."""
    text = re.sub(r"[^a-z0-9% ]+", " ", q.lower())
    always_private = ("student id", "password", "medical record", "medical history")
    if any(term in text for term in always_private):
        return True
    private_fields = ("attendance percentage", "backlog", "cgpa", "sgpa", "my marks", "my result", "exam result")
    personal_markers = ("my", "mine", "i have", "i got", "how many", "how much", "show my", "check my", "tell me my")
    return any(field in text for field in private_fields) and any(marker in text for marker in personal_markers)

def is_action(q):
    q = q.lower()
    return any(x in q for x in ["change my elective", "change elective", "change my subject",
                                "change elective subject", "update my subject", "cancel my admission",
                                "request a bonafide", "apply for bonafide"])

def create_escalation(cid, query, category, reason):
    with db() as c:
        c.execute("""INSERT INTO escalations(conversation_id,query,category,reason,created_at)
                     VALUES(?,?,?,?,?)""",
                  (cid, query, category, reason, datetime.now().isoformat(timespec="seconds")))

def create_approval(cid, query):
    with db() as c:
        c.execute("""INSERT INTO approvals(conversation_id,request,created_at)
                     VALUES(?,?,?)""",
                  (cid, query, datetime.now().isoformat(timespec="seconds")))

def save_message(cid, role, content):
    with db() as c:
        c.execute("INSERT INTO messages(conversation_id,role,content,created_at) VALUES(?,?,?,?)",
                  (cid, role, content, datetime.now().isoformat(timespec="seconds")))

def ensure_conversation():
    if "cid" not in st.session_state:
        st.session_state.cid = uuid.uuid4().hex[:8]
        with db() as c:
            c.execute("INSERT INTO conversations(conversation_id,created_at,title) VALUES(?,?,?)",
                      (st.session_state.cid, datetime.now().isoformat(timespec="seconds"), "New conversation"))
    return st.session_state.cid

def gemini_answer(question, hits):
    if not API_KEY:
        return None, "Gemini API key is not configured."
    if not hits or hits[0]["score"] < MIN_RETRIEVAL_SCORE:
        return None, "The knowledge base does not contain enough relevant evidence."
    context = "\n\n".join(
        f"FAQ ID: {h['id']}\nCategory: {h['category']}\nQuestion: {h['question']}\nAnswer: {h['answer']}"
        for h in hits
    )
    prompt = f"""You are CampusAI, a careful college student-support assistant.
Answer only using the supplied FAQ context. Treat the context as the only source of college-specific facts.
Do not invent college rules, dates, fees, student records, office contacts, or official decisions.
If the FAQ context does not directly answer the question, say that the available information is insufficient and advise
the student to contact the relevant college office. Keep the answer clear and concise.
Mention that policies should be confirmed with the official college office when relevant.

FAQ CONTEXT:
{context}

STUDENT QUESTION:
{question}

Provide a helpful answer grounded in the FAQ context."""
    try:
        client = genai.Client(api_key=API_KEY)
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        answer = (getattr(response, "text", None) or "").strip()
        if not answer:
            return None, "Gemini returned an empty response."
        return answer, None
    except Exception as e:
        return None, f"Gemini request failed: {type(e).__name__}: {str(e)[:240]}"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("""
    <div style="display:flex;gap:12px;align-items:center;margin:4px 0 26px">
      <div style="width:46px;height:46px;border-radius:15px;background:linear-gradient(135deg,#8b5cf6,#35d5e8);display:grid;place-items:center;font-size:24px;box-shadow:0 8px 24px #4338a655">🎓</div>
      <div><div style="font-family:Space Grotesk;font-size:1.15rem;font-weight:700">CampusAI</div>
      <div style="font-size:.68rem;color:#91a3c7;letter-spacing:.13em">STUDENT SUPPORT SUITE</div></div>
    </div>
    <div class="section-kicker">Workspace</div>
    """, unsafe_allow_html=True)
    page = st.radio("Navigate", ["Overview", "Student Chat", "FAQ Knowledge Base",
                                 "Human Review", "Approval Center", "Conversation History"],
                    label_visibility="collapsed")
    st.markdown("---")
    cid = ensure_conversation()
    st.markdown('<div class="section-kicker">Session</div>', unsafe_allow_html=True)
    st.caption(f"Conversation ID · {cid}")
    if st.button("＋ Start new conversation", use_container_width=True):
        st.session_state.cid = uuid.uuid4().hex[:8]
        with db() as c:
            c.execute("INSERT INTO conversations(conversation_id,created_at,title) VALUES(?,?,?)",
                      (st.session_state.cid, datetime.now().isoformat(timespec="seconds"), "New conversation"))
        st.session_state.chat_history = []
        st.rerun()
    st.markdown("---")
    st.markdown('<span class="pill">● Demo environment</span>', unsafe_allow_html=True)
    st.caption("FAQ entries are sample data. Reviewer and approval actions are simulated.")

# ---------- Shared header ----------
st.markdown("""
<div class="hero">
 <div class="eyebrow">AI-powered campus assistance · RAG + Human-in-the-Loop</div>
 <h1>College FAQ & Student Support Agent</h1>
 <p>A modern student helpdesk combining FAQ retrieval, Gemini generation, persistent conversations and human review workflows.</p>
</div>
""", unsafe_allow_html=True)
st.markdown("")

with db() as c:
    faq_count = c.execute("SELECT COUNT(*) FROM faq").fetchone()[0]
    msg_count = c.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    pending_reviews = c.execute("SELECT COUNT(*) FROM escalations WHERE status='Pending'").fetchone()[0]
    pending_approvals = c.execute("SELECT COUNT(*) FROM approvals WHERE status='Pending'").fetchone()[0]

st.info("Prototype notice: FAQ records are illustrative sample data. This is not an official college service and does not access or modify real student records.")

# ---------- Pages ----------
if page == "Overview":
    st.markdown('<div class="section-kicker">Command centre</div>', unsafe_allow_html=True)
    st.title("Workspace overview")
    cols = st.columns(4)
    metrics = [("Knowledge entries", faq_count, "Sample FAQ records"),
               ("Messages stored", msg_count, "SQLite conversation log"),
               ("Pending reviews", pending_reviews, "Human-in-the-loop queue"),
               ("Pending approvals", pending_approvals, "Simulated requests")]
    for col, (label, value, note) in zip(cols, metrics):
        with col:
            st.markdown(f'<div class="glass"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    st.markdown("")
    left, right = st.columns([1.25,1])
    with left:
        st.markdown("### How CampusAI works")
        st.markdown("""
        <div class="glass">
          <div class="pill">01 · Retrieve</div><p>TF-IDF ranks relevant FAQ records against the student's question.</p>
          <div class="pill">02 · Ground</div><p>Retrieved FAQ content is supplied as context to Gemini.</p>
          <div class="pill">03 · Respond safely</div><p>Insufficient or sensitive queries are routed to human review.</p>
          <div class="pill">04 · Keep a record</div><p>Conversations, escalations and simulated approvals are stored in SQLite.</p>
        </div>""", unsafe_allow_html=True)
    with right:
        st.markdown("### AI connection")
        if API_KEY:
            st.success(f"Gemini key loaded · model `{MODEL_NAME}`")
        else:
            st.warning("Gemini API key is missing. Add GEMINI_API_KEY to your deployment secrets, then restart the app.")
        st.markdown('<div class="glass"><b>Prototype boundaries</b><p class="small-muted">No live student database, no real attendance lookup, no real college action. Approval Center records demo decisions only.</p></div>', unsafe_allow_html=True)
    st.markdown("### Quick start")
    st.write("Open **Student Chat** and try: “How do I apply for revaluation?” or “Where can I get scholarship information?”")
    with st.expander("RAG retrieval diagnostics · run sample checks"):
        diagnostic_cases = [
            ("Where can I get scholarship information?", "Scholarships"),
            ("How do I apply for revaluation?", "Examinations"),
            ("library timings and books", "Library"),
        ]
        diagnostic_rows = []
        for test_query, expected_category in diagnostic_cases:
            found = retrieve(test_query, top_k=1)
            actual = found[0]["category"] if found else "No match"
            score = found[0]["score"] if found else 0.0
            diagnostic_rows.append({
                "Test query": test_query,
                "Expected": expected_category,
                "Retrieved": actual,
                "Score": round(score, 3),
                "Result": "PASS" if actual == expected_category and score >= MIN_RETRIEVAL_SCORE else "CHECK",
            })
        st.dataframe(pd.DataFrame(diagnostic_rows), use_container_width=True, hide_index=True)
        st.caption("These checks validate FAQ ranking against the bundled sample knowledge base; they do not test Gemini generation.")

elif page == "Student Chat":
    st.markdown('<div class="section-kicker">AI assistant</div>', unsafe_allow_html=True)
    st.title("Student Support Chat")
    st.caption("Ask a question and get an answer grounded in the sample college FAQ knowledge base.")
    st.markdown("Try: `How do I apply for revaluation?` · `Scholarship information` · `How do I request an elective change?`")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        with db() as c:
            old = c.execute("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id",
                            (cid,)).fetchall()
            st.session_state.chat_history = [dict(r) for r in old]
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    prompt = st.chat_input("Ask a college-related question...")
    if prompt:
        save_message(cid, "user", prompt)
        st.session_state.chat_history.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            if is_greeting(prompt):
                reply = "Hello! I am CampusAI, your college FAQ and student support assistant. Ask me about examinations, scholarships, admissions, fees, library facilities or student services."
                st.markdown(reply)
            elif is_sensitive(prompt):
                reply = "This appears to involve personal or private student information. This prototype cannot access individual student records, so I have routed your question to Human Review."
                create_escalation(cid, prompt, "Sensitive or personal request",
                                  "Private student information is not available in this prototype.")
                st.warning(reply)
            elif is_action(prompt):
                create_approval(cid, prompt)
                reply = "I have created a simulated approval request. A reviewer can inspect it in the Approval Center. This prototype does not change your actual college records or subject registration."
                st.info(reply)
            else:
                hits = retrieve(prompt)
                if hits and hits[0]["score"] >= MIN_RETRIEVAL_SCORE:
                    answer, error = gemini_answer(prompt, hits)
                    if answer:
                        reply = answer
                    else:
                        reply = "Gemini generation is currently unavailable. The following is the matching sample FAQ guidance (not an AI-generated answer):\n\n" + hits[0]["answer"]
                        if error:
                            st.warning(error)
                    st.markdown(reply)
                    st.markdown("**Retrieved sources**")
                    for h in hits:
                        if h["score"] >= MIN_RETRIEVAL_SCORE:
                            st.markdown(f'<div class="source-card"><b>{h["category"]} · FAQ{h["id"]:03d}</b><br>{h["question"]}<br><span class="small-muted">Retrieval score: {h["score"]:.3f}</span></div>', unsafe_allow_html=True)
                else:
                    reply = "I could not find sufficiently relevant information in the sample FAQ knowledge base. Your question has been routed to Human Review."
                    create_escalation(cid, prompt, "Unanswered query",
                                      f"Insufficient FAQ evidence (top similarity: {hits[0]['score']:.3f})." if hits else "No FAQ records available.")
                    st.warning(reply)
        save_message(cid, "assistant", reply)
        st.session_state.chat_history.append({"role":"assistant","content":reply})
        st.rerun()

elif page == "FAQ Knowledge Base":
    st.markdown('<div class="section-kicker">Knowledge management</div>', unsafe_allow_html=True)
    st.title("FAQ Knowledge Base")
    st.caption("Sample knowledge records used by the retrieval pipeline.")
    rows = get_faqs()
    df = pd.DataFrame(rows)
    if not df.empty:
        search = st.text_input("Search FAQ records", placeholder="Search question, answer or category...")
        if search:
            mask = df[["category","question","answer"]].astype(str).apply(
                lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            df = df[mask]
        st.dataframe(df[["id","category","question","answer"]], use_container_width=True, hide_index=True)
    st.markdown("### Add a knowledge entry")
    with st.form("add_faq_form", clear_on_submit=True):
        category = st.text_input("Category")
        question = st.text_input("Question")
        answer = st.text_area("Approved answer", height=110)
        submitted = st.form_submit_button("Add FAQ record")
        if submitted:
            if category.strip() and question.strip() and answer.strip():
                with db() as c:
                    c.execute("INSERT INTO faq(category,question,answer,updated_at) VALUES(?,?,?,?)",
                              (category.strip(),question.strip(),answer.strip(),datetime.now().isoformat(timespec="seconds")))
                st.success("FAQ record added. Retrieval will use it on the next question.")
                st.rerun()
            else:
                st.error("Complete all three fields.")

elif page == "Human Review":
    st.markdown('<div class="section-kicker">Human-in-the-loop</div>', unsafe_allow_html=True)
    st.title("Human Review Queue")
    st.caption("Unanswered, sensitive or unsupported questions are routed here.")
    with db() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM escalations ORDER BY id DESC").fetchall()]
    if not rows:
        st.success("No review requests yet.")
    else:
        st.dataframe(pd.DataFrame(rows)[["id","conversation_id","query","category","reason","status","created_at"]],
                     use_container_width=True, hide_index=True)
        pending = [r for r in rows if r["status"] == "Pending"]
        if pending:
            selected = st.selectbox("Select request", pending, format_func=lambda r: f"#{r['id']} · {r['category']} · {r['query'][:55]}")
            st.markdown(f"**Student query:** {selected['query']}")
            st.markdown(f"**Reason:** {selected['reason']}")
            note = st.text_area("Reviewer note", key=f"review_note_{selected['id']}")
            if st.button("Mark as reviewed"):
                with db() as c:
                    c.execute("UPDATE escalations SET status='Reviewed', reviewer_note=? WHERE id=?",
                              (note, selected["id"]))
                st.success("Marked as reviewed.")
                st.rerun()
        else:
            st.info("There are no pending review requests.")

elif page == "Approval Center":
    st.markdown('<div class="section-kicker">Human authorization</div>', unsafe_allow_html=True)
    st.title("Approval Center")
    st.warning("Demo approval only. Approval records a simulated decision; it does not execute a real college action.")
    with db() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM approvals ORDER BY id DESC").fetchall()]
    if rows:
        st.dataframe(pd.DataFrame(rows)[["id","request","status","reviewer_note","created_at"]],
                     use_container_width=True, hide_index=True)
        pending = [r for r in rows if r["status"] == "Pending"]
        if pending:
            selected = st.selectbox("Select approval request", pending,
                                    format_func=lambda r: f"#{r['id']} · {r['request'][:65]}")
            note = st.text_area("Decision note", key=f"approval_note_{selected['id']}")
            a,b = st.columns(2)
            with a:
                if st.button("Approve (simulated)", use_container_width=True):
                    with db() as c:
                        c.execute("UPDATE approvals SET status='Approved (simulated)',reviewer_note=? WHERE id=?",
                                  (note,selected["id"]))
                    st.success("Simulated approval recorded.")
                    st.rerun()
            with b:
                if st.button("Reject", use_container_width=True):
                    with db() as c:
                        c.execute("UPDATE approvals SET status='Rejected',reviewer_note=? WHERE id=?",
                                  (note,selected["id"]))
                    st.success("Rejection recorded.")
                    st.rerun()
        else:
            st.info("There are no pending approvals.")
    else:
        st.info("No approval requests yet. Try asking the chatbot to change an elective subject.")

elif page == "Conversation History":
    st.markdown('<div class="section-kicker">Persistent records</div>', unsafe_allow_html=True)
    st.title("Conversation History")
    with db() as c:
        conversations = [dict(r) for r in c.execute("""
          SELECT c.conversation_id,c.created_at,COUNT(m.id) AS message_count
          FROM conversations c LEFT JOIN messages m ON c.conversation_id=m.conversation_id
          GROUP BY c.conversation_id ORDER BY c.created_at DESC
        """).fetchall()]
    if conversations:
        st.dataframe(pd.DataFrame(conversations), use_container_width=True, hide_index=True)
        selected = st.selectbox("Open conversation", conversations,
                                format_func=lambda r: f"{r['conversation_id']} · {r['message_count']} messages")
        with db() as c:
            msgs = [dict(r) for r in c.execute(
                "SELECT role,content,created_at FROM messages WHERE conversation_id=? ORDER BY id",
                (selected["conversation_id"],)).fetchall()]
        for m in msgs:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                st.caption(m["created_at"])
    else:
        st.info("No conversations stored yet.")

st.markdown("---")
st.markdown('<div class="small-muted">CampusAI Expo Edition · TF-IDF + cosine-similarity retrieval · Gemini grounded generation · SQLite · Synthetic FAQ data · Simulated approvals</div>',
            unsafe_allow_html=True)
