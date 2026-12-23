import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
import asyncio
import json
import re
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

MODEL_NAME = "gemini-3.5-flash-lite"
API_KEY_URL = "https://aistudio.google.com/apikey"

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Lexis · Intelligent Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, closed on phones
)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("conversation_history", []),
    ("last_keywords", []),
    ("pending_question", None),
    ("vector_store", None),
    ("theme", "dark"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"


def queue_question(question):
    st.session_state.pending_question = question


def clear_session():
    st.session_state.conversation_history = []
    st.session_state.last_keywords = []
    st.session_state.pending_question = None
    st.session_state.vector_store = None


# ─────────────────────────────────────────────
# THEMES
# ─────────────────────────────────────────────
THEMES = {
    "dark": """
        color-scheme: dark;
        --bg: #08080f;
        --panel: #0c0b14;
        --surface: #12111b;
        --field: #15141f;
        --text: #e8e2d2;
        --muted: rgba(215,200,160,.66);
        --accent: #d4aa60;
        --accent-soft: rgba(212,170,96,.09);
        --border: rgba(212,170,96,.26);
        --user: #a9bdf5;
        --glow: rgba(180,140,80,.13);
    """,
    "light": """
        color-scheme: light;
        --bg: #faf7f0;
        --panel: #f2ede1;
        --surface: #ffffff;
        --field: #ffffff;
        --text: #25211a;
        --muted: #6b614c;
        --accent: #8a6420;
        --accent-soft: rgba(138,100,32,.09);
        --border: rgba(138,100,32,.28);
        --user: #3550a8;
        --glow: rgba(212,170,96,.18);
    """,
}

st.markdown(f"<style>:root {{ {THEMES[st.session_state.theme]} }}</style>", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse 80% 60% at 50% -10%, var(--glow) 0%, transparent 70%), var(--bg) !important;
}
[data-testid="stMain"], [data-testid="stMainBlockContainer"] { background: transparent !important; }
[data-testid="stMainBlockContainer"] { max-width: 900px !important; }

/* ── Streamlit chrome ── */
#MainMenu, footer { visibility: hidden !important; }
header[data-testid="stHeader"] { visibility: hidden !important; background: transparent !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapsedControl"] *,
[data-testid="collapsedControl"], [data-testid="collapsedControl"] *,
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] * {
    visibility: visible !important;
    color: var(--accent) !important;
}

/* ── Top-right controls ── */
.st-key-topbar {
    position: fixed;
    top: .7rem;
    right: 1rem;
    z-index: 999991;
    width: auto !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: .5rem !important;
}
.st-key-topbar > div { width: auto !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--panel) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"][aria-expanded="true"],
[data-testid="stSidebar"][data-collapsed="false"] {
    min-width: min(320px, 88vw) !important;
    max-width: min(320px, 88vw) !important;
    width: min(320px, 88vw) !important;
}
.lexis-wordmark {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    font-weight: 600;
    color: var(--accent);
}
.lexis-tagline, .sidebar-label {
    font-size: .68rem;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: var(--muted);
}
.sidebar-label { margin-top: 1rem; }

/* ── Text, labels, radio ── */
[data-testid="stWidgetLabel"] *, [data-testid="stRadio"] label *,
[data-testid="stMarkdownContainer"], [data-testid="stSpinner"] * { color: var(--text) !important; }

/* ── Inputs ── */
[data-testid="stTextInput"] div:has(> input),
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInputRootElement"] {
    background: var(--field) !important;
    border-color: var(--border) !important;
}
[data-testid="stTextInput"] input, [data-testid="stTextInput"] button {
    background: transparent !important;
    color: var(--text) !important;
}
input::placeholder, textarea::placeholder { color: var(--muted) !important; opacity: 1 !important; }

/* ── File uploader ── */
[data-testid="stFileUploaderDropzone"] {
    background: var(--field) !important;
    border: 1px dashed var(--border) !important;
}
[data-testid="stFileUploader"] * { color: var(--text) !important; }
[data-testid="stFileUploader"] button { background: var(--surface) !important; border-color: var(--border) !important; }
[data-testid="stFileChip"], [data-testid="stFileUploaderFile"] { background: var(--surface) !important; }

/* ── Alerts ── */
[data-testid="stAlertContainer"] { background: var(--accent-soft) !important; border: 1px solid var(--border); }
[data-testid="stAlertContainer"] * { color: var(--text) !important; }

/* ── Buttons & links ── */
.stButton > button, [data-testid="stLinkButton"] a, .download-btn {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--accent) !important;
    font-size: .76rem !important;
    text-decoration: none !important;
    min-height: 2.3rem;
    padding: .4rem .85rem !important;
}
.stButton > button *, [data-testid="stLinkButton"] a * { color: var(--accent) !important; font-size: .76rem !important; }
.stButton > button:hover, [data-testid="stLinkButton"] a:hover, .download-btn:hover {
    border-color: var(--accent) !important;
}
.stButton > button[kind="primary"] { background: var(--accent-soft) !important; border-color: var(--accent) !important; }
.stButton > button:disabled { opacity: .5; }
.download-btn { display: inline-flex; align-items: center; }

/* ── Chat input bar ── */
[data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: var(--bg) !important; }
[data-testid="stBottomBlockContainer"] { max-width: 900px !important; }
[data-testid="stChatInput"] > div {
    background: var(--field) !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stChatInput"] div { background-color: transparent !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; caret-color: var(--accent); }
[data-testid="stChatInput"] button { color: var(--accent) !important; }

/* ── Header & stats ── */
.main-header { text-align: center; padding: 1.5rem 0 2rem; }
.main-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2rem, 7vw, 3.4rem);
    font-weight: 600;
    line-height: 1.15;
    color: var(--text);
}
.main-title em { font-style: italic; color: var(--accent); }
.main-subtitle {
    margin-top: .9rem;
    font-size: .78rem;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: var(--muted);
}
.stats-bar { display: flex; flex-wrap: wrap; gap: 1rem 2rem; justify-content: center; margin-bottom: 1.5rem; }
.stat-item { text-align: center; }
.stat-num { display: block; font-family: 'Playfair Display', serif; font-size: 1.5rem; color: var(--accent); }
.stat-label { font-size: .65rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }

/* ── Chat messages ── */
[class*="st-key-msg_"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.3rem;
    overflow-wrap: anywhere;
}
[class*="st-key-msg_"] pre, [class*="st-key-msg_"] table { max-width: 100%; overflow-x: auto; }
[class*="st-key-msg_"] code, [class*="st-key-msg_"] pre { background: var(--accent-soft) !important; color: var(--text) !important; }
.response-role { font-size: .68rem; font-weight: 500; letter-spacing: .18em; text-transform: uppercase; }
.role-user { color: var(--user); }
.role-assistant { color: var(--accent); }

/* ── Suggested questions ── */
.keywords-title { font-size: .68rem; letter-spacing: .2em; text-transform: uppercase; color: var(--muted); }
.st-key-chips { display: flex !important; flex-direction: row !important; flex-wrap: wrap !important; gap: .5rem !important; }
.st-key-chips > div { width: auto !important; max-width: 100%; }
.st-key-chips button { border-radius: 100px !important; }
.st-key-chips button * { white-space: normal !important; text-align: left; }

/* ── Empty state ── */
.empty-state { max-width: 480px; margin: 2rem auto; text-align: center; font-size: .85rem; color: var(--muted); }

/* ── Phones ── */
@media (max-width: 640px) {
    .st-key-topbar { top: .5rem; right: .5rem; gap: .35rem !important; }
    /* the open sidebar covers the screen on phones, so tuck the buttons away behind it */
    .stApp:has([data-testid="stSidebar"][data-collapsed="false"]) .st-key-topbar { display: none !important; }
    .st-key-topbar a, .st-key-topbar button { padding: .3rem .6rem !important; }
    [data-testid="stMainBlockContainer"] { padding-left: 1rem !important; padding-right: 1rem !important; }
    [data-testid="stBottomBlockContainer"] { padding: .5rem 1rem 1rem !important; }
    .main-subtitle { letter-spacing: .08em; font-size: .7rem; }
    .stats-bar { gap: .75rem 1.25rem; }
    [class*="st-key-msg_"] { padding: .85rem 1rem; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    return splitter.split_text(text)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_vector_store(text_chunks):
    # kept in memory per visitor, so one person's documents are never served to another
    return FAISS.from_texts(text_chunks, embedding=get_embeddings())


def get_qa_chain(api_key):
    prompt_template = """
You are Lexis, a precise and eloquent document intelligence assistant.
Using only the context provided, deliver a thorough, well-structured answer.
If the information is not present in the context, respond with:
"This detail is not available within the uploaded documents."
Never fabricate information.

Earlier conversation (use it only to understand what the question refers to):
{history}

Context:
{context}

Question:
{question}

Provide a clear, detailed, and professionally worded answer:
"""
    model = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=api_key)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question", "history"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)


def answer_question(api_key, question):
    store = st.session_state.vector_store
    recent = st.session_state.conversation_history[-3:]
    history = "\n".join(f"Q: {q}\nA: {a[:600]}" for q, a, *_ in recent) or "None"

    docs = store.similarity_search(question, k=5)
    if recent:  # helps with follow-ups such as "tell me more about that"
        seen = {d.page_content for d in docs}
        docs += [d for d in store.similarity_search(recent[-1][0], k=2) if d.page_content not in seen]

    response = get_qa_chain(api_key).invoke(
        {"input_documents": docs, "question": question, "history": history}
    )
    return response["output_text"]


def get_keyword_suggestions(api_key, user_question, answer_text):
    """Ask Gemini to suggest 6 follow-up keywords/short questions."""
    suggestion_prompt = f"""
Based on the following question and answer from a document, suggest exactly 6 short, insightful follow-up questions or keyword phrases (max 7 words each) that a reader might want to explore next.

Original question: {user_question}
Answer summary: {answer_text[:600]}

Return ONLY a JSON array of 6 strings. Example:
["What are the key financial metrics?", "Regulatory compliance overview", ...]
Do not include any other text or explanation.
"""
    try:
        model = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=api_key)
        content = model.invoke(suggestion_prompt).content
        if isinstance(content, list):  # newer models can return a list of blocks
            content = "".join(
                part if isinstance(part, str) else part.get("text", "") for part in content
            )
        raw = re.sub(r"```json|```", "", content).strip()
        suggestions = json.loads(raw)
        return [str(s) for s in suggestions[:6]] if isinstance(suggestions, list) else []
    except Exception:
        return []


def render_message(role: str, content: str, key):
    role_label = "You" if role == "user" else "◈ Lexis"
    with st.container(key=f"msg_{role}_{key}"):
        st.markdown(f'<div class="response-role role-{role}">{role_label}</div>', unsafe_allow_html=True)
        st.markdown(content.replace("$", "\\$"))  # stop prices being read as maths


# ─────────────────────────────────────────────
# TOP-RIGHT CONTROLS
# ─────────────────────────────────────────────
with st.container(key="topbar"):
    st.link_button("Get Gemini API key ↗", API_KEY_URL)
    st.button(
        "☀ Light" if st.session_state.theme == "dark" else "☾ Dark",
        key="theme_toggle",
        on_click=toggle_theme,
    )


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="lexis-wordmark">◈ Lexis</div>', unsafe_allow_html=True)
    st.markdown('<div class="lexis-tagline">Document Intelligence Platform</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">AI Model</div>', unsafe_allow_html=True)
    st.radio("AI Model", ("Google Gemini",), label_visibility="collapsed")

    st.markdown('<div class="sidebar-label">API Credentials</div>', unsafe_allow_html=True)
    api_key = st.text_input("Google AI API Key", type="password", placeholder="Paste your key")
    if not api_key:
        st.warning("An API key is required to proceed.")

    st.markdown('<div class="sidebar-label">Document Corpus</div>', unsafe_allow_html=True)
    pdf_docs = st.file_uploader(
        "Upload PDF documents",
        accept_multiple_files=True,
        type=["pdf"],
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    process_clicked = col1.button("Analyse", type="primary")
    col2.button("Clear Session", on_click=clear_session)

    if process_clicked:
        if pdf_docs and api_key:
            with st.spinner("Indexing corpus…"):
                chunks = get_text_chunks(get_pdf_text(pdf_docs))
                st.session_state.vector_store = get_vector_store(chunks)
            st.success(f"✦ {len(pdf_docs)} document(s) indexed — {len(chunks)} segments")
        elif not api_key:
            st.error("Please enter your API key.")
        else:
            st.error("Please upload at least one PDF.")

    # Download history
    if st.session_state.conversation_history:
        st.markdown("---")
        st.markdown('<div class="sidebar-label">Export</div>', unsafe_allow_html=True)
        df = pd.DataFrame(
            st.session_state.conversation_history,
            columns=["Question", "Answer", "Timestamp", "Documents"],
        )
        csv_bytes = base64.b64encode(df.to_csv(index=False).encode()).decode()
        st.markdown(
            f'<a class="download-btn" href="data:file/csv;base64,{csv_bytes}" download="lexis_session.csv">↓ Export Session Log</a>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="main-title">Document <em>Intelligence</em>,<br>Redefined</div>
    <div class="main-subtitle">Semantic analysis · Contextual retrieval · Precision answers</div>
</div>
""", unsafe_allow_html=True)

history = st.session_state.conversation_history
indexed = st.session_state.vector_store is not None
ready = bool(api_key) and indexed

st.markdown(f"""
<div class="stats-bar">
    <div class="stat-item">
        <span class="stat-num">{len(pdf_docs) if pdf_docs else 0}</span>
        <span class="stat-label">Documents Loaded</span>
    </div>
    <div class="stat-item">
        <span class="stat-num">{len(history)}</span>
        <span class="stat-label">Queries This Session</span>
    </div>
    <div class="stat-item">
        <span class="stat-num">{'Active' if indexed else '—'}</span>
        <span class="stat-label">Index Status</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Conversation, oldest first ──
for i, (q, a, _, _) in enumerate(history):
    render_message("user", q, i)
    render_message("assistant", a, i)

# ── New question: typed in the box, or a clicked suggestion ──
typed = st.chat_input(
    "Ask about your documents…" if ready else "Add API key, then Analyse",
    disabled=not ready,
)
question = typed or st.session_state.pending_question
st.session_state.pending_question = None

if question and ready:
    render_message("user", question, len(history))
    try:
        with st.spinner("Retrieving insights…"):
            answer = answer_question(api_key, question)
    except Exception as error:
        st.error(f"Could not get an answer: {error}")
    else:
        history.append((
            question,
            answer,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ", ".join(p.name for p in pdf_docs) if pdf_docs else "",
        ))
        with st.spinner("Generating follow-up suggestions…"):
            st.session_state.last_keywords = get_keyword_suggestions(api_key, question, answer)
        st.rerun()  # redraw so the counter, export and suggestions are up to date

# ── Suggested questions ──
if st.session_state.last_keywords:
    st.markdown('<div class="keywords-title">◦ Suggested Explorations</div>', unsafe_allow_html=True)
    with st.container(key="chips"):
        for i, suggestion in enumerate(st.session_state.last_keywords):
            st.button(
                suggestion,
                key=f"kw_{len(history)}_{i}",
                on_click=queue_question,
                args=(suggestion,),
                disabled=not ready,
            )

# ── Empty state ──
if not history and not question:
    st.markdown("""
    <div class="empty-state">
        Upload your documents via the sidebar, click <strong>Analyse</strong>,
        then ask any question about them.
    </div>
    """, unsafe_allow_html=True)
