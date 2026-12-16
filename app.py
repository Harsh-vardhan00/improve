import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
import os
import asyncio
import re
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
import html
import json

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Lexis · Intelligent Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

# ─────────────────────────────────────────────
# GLOBAL CSS  –  UI8 Dubai luxury dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #08080f !important;
    color: #e8e6e0 !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 60% at 50% -10%, rgba(180,140,80,.13) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 100% 100%, rgba(100,80,180,.07) 0%, transparent 60%),
        #08080f !important;
}

/* hide streamlit chrome, keep the sidebar toggle */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { visibility: hidden !important; }
header { background: transparent !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button { visibility: visible !important; color: #a89060 !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(12,11,20,.95) !important;
    border-right: 1px solid rgba(180,140,60,.14) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stSidebar"][aria-expanded="true"] { min-width: min(320px, 88vw) !important; max-width: min(320px, 88vw) !important; }

/* ── Wordmark ── */
.lexis-wordmark {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    font-weight: 600;
    letter-spacing: .04em;
    color: #d4aa60;
    display: flex;
    align-items: center;
    gap: .5rem;
    margin-bottom: .25rem;
    animation: fadeSlideDown .6s ease both;
}
.lexis-tagline {
    font-size: .72rem;
    font-weight: 300;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: rgba(200,185,150,.45);
    margin-bottom: 2rem;
    animation: fadeSlideDown .7s ease both;
}
.diamond { color: #d4aa60; font-size: 1.1rem; }

/* ── Section labels ── */
.sidebar-label {
    font-size: .68rem;
    font-weight: 500;
    letter-spacing: .2em;
    text-transform: uppercase;
    color: rgba(200,185,140,.38);
    margin: 1.6rem 0 .6rem;
}

/* ── Inputs ── */
[data-testid="stTextInput"] input,
.stTextInput input {
    background: rgba(255,255,255,.035) !important;
    border: 1px solid rgba(180,150,70,.2) !important;
    border-radius: 10px !important;
    color: #e0d8c8 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: .82rem !important;
    padding: .65rem 1rem !important;
    transition: border-color .25s, box-shadow .25s;
}
[data-testid="stTextInput"] input:focus {
    border-color: rgba(212,170,96,.55) !important;
    box-shadow: 0 0 0 3px rgba(212,170,96,.08) !important;
    outline: none !important;
}
[data-testid="stTextInput"] label,
.stTextInput label {
    font-size: .72rem !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
    color: rgba(200,185,140,.5) !important;
    margin-bottom: .4rem !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 1px dashed rgba(212,170,96,.22) !important;
    border-radius: 12px !important;
    background: rgba(212,170,96,.025) !important;
    padding: 1rem !important;
    transition: border-color .25s;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(212,170,96,.45) !important;
}
[data-testid="stFileUploader"] label {
    color: rgba(200,185,140,.6) !important;
    font-size: .78rem !important;
}

/* ── Buttons ── */
.stButton > button {
    background: transparent !important;
    border: 1px solid rgba(212,170,96,.35) !important;
    color: #d4aa60 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: .78rem !important;
    font-weight: 500 !important;
    letter-spacing: .1em !important;
    text-transform: uppercase !important;
    border-radius: 8px !important;
    padding: .55rem 1.2rem !important;
    transition: all .22s ease !important;
}
.stButton > button:hover {
    background: rgba(212,170,96,.1) !important;
    border-color: rgba(212,170,96,.7) !important;
    box-shadow: 0 0 18px rgba(212,170,96,.12) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Process primary button */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, rgba(212,170,96,.2), rgba(180,130,60,.35)) !important;
    border-color: rgba(212,170,96,.6) !important;
}

/* ── Radio ── */
[data-testid="stRadio"] label {
    color: rgba(200,185,150,.6) !important;
    font-size: .78rem !important;
}
[data-testid="stRadio"] > div { gap: .5rem !important; }

/* ── Main header ── */
.main-header {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
    animation: fadeSlideDown .8s ease both;
}
.main-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.4rem, 5vw, 3.6rem);
    font-weight: 600;
    color: #e8e0cc;
    line-height: 1.15;
    letter-spacing: -.01em;
}
.main-title em {
    font-style: italic;
    color: #d4aa60;
}
.main-subtitle {
    margin-top: .9rem;
    font-size: .85rem;
    font-weight: 300;
    letter-spacing: .22em;
    text-transform: uppercase;
    color: rgba(200,185,140,.4);
}
.header-rule {
    width: 60px;
    height: 1px;
    background: linear-gradient(90deg, transparent, #d4aa60, transparent);
    margin: 1.4rem auto 0;
}

/* ── Query input card ── */
.query-wrap {
    max-width: 820px;
    margin: 0 auto 2.5rem;
    animation: fadeSlideUp .7s .2s ease both;
}
.query-label {
    font-size: .7rem;
    letter-spacing: .2em;
    text-transform: uppercase;
    color: rgba(200,185,140,.4);
    margin-bottom: .6rem;
}

/* ── Response card ── */
.response-card {
    max-width: 820px;
    margin: 0 auto 1.6rem;
    background: rgba(255,255,255,.028);
    border: 1px solid rgba(212,170,96,.12);
    border-radius: 16px;
    overflow: hidden;
    animation: fadeSlideUp .5s ease both;
}
.response-header {
    display: flex;
    align-items: center;
    gap: .75rem;
    padding: .9rem 1.4rem;
    border-bottom: 1px solid rgba(212,170,96,.08);
    background: rgba(212,170,96,.04);
}
.response-role {
    font-size: .68rem;
    font-weight: 500;
    letter-spacing: .18em;
    text-transform: uppercase;
}
.role-user { color: rgba(180,200,255,.6); }
.role-assistant { color: #d4aa60; }
.role-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}
.response-body {
    padding: 1.3rem 1.6rem;
    font-size: .92rem;
    line-height: 1.75;
    color: #ddd5c0;
}

/* ── Keyword suggestions ── */
.keywords-wrap {
    max-width: 820px;
    margin: 0 auto 2.5rem;
    animation: fadeSlideUp .6s .1s ease both;
}
.keywords-title {
    font-size: .68rem;
    letter-spacing: .2em;
    text-transform: uppercase;
    color: rgba(200,185,140,.35);
    margin-bottom: .75rem;
}
.keywords-grid {
    display: flex;
    flex-wrap: wrap;
    gap: .5rem;
}
.keyword-chip {
    display: inline-block;
    padding: .42rem 1rem;
    border: 1px solid rgba(212,170,96,.22);
    border-radius: 100px;
    font-size: .76rem;
    color: rgba(212,170,96,.8);
    background: rgba(212,170,96,.04);
    cursor: pointer;
    transition: all .2s;
    font-family: 'DM Sans', sans-serif;
}
.keyword-chip:hover {
    background: rgba(212,170,96,.12);
    border-color: rgba(212,170,96,.55);
    transform: translateY(-1px);
}

/* ── Stats bar ── */
.stats-bar {
    display: flex;
    gap: 2rem;
    justify-content: center;
    margin: 0 auto 3rem;
    max-width: 820px;
    animation: fadeSlideUp .7s .3s ease both;
}
.stat-item { text-align: center; }
.stat-num {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    color: #d4aa60;
    display: block;
}
.stat-label {
    font-size: .65rem;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: rgba(200,185,140,.35);
}

/* ── Empty state ── */
.empty-state {
    max-width: 480px;
    margin: 3rem auto;
    text-align: center;
    opacity: .55;
    animation: pulse 3s ease-in-out infinite;
}
.empty-icon {
    font-size: 3rem;
    margin-bottom: 1.2rem;
    display: block;
}
.empty-text {
    font-size: .85rem;
    line-height: 1.6;
    color: rgba(200,185,140,.5);
}

/* ── Download link ── */
.download-btn {
    display: inline-flex;
    align-items: center;
    gap: .5rem;
    padding: .55rem 1.2rem;
    border: 1px solid rgba(212,170,96,.3);
    border-radius: 8px;
    color: #d4aa60 !important;
    text-decoration: none !important;
    font-size: .76rem;
    letter-spacing: .1em;
    text-transform: uppercase;
    background: transparent;
    transition: all .22s;
}
.download-btn:hover {
    background: rgba(212,170,96,.1);
    border-color: rgba(212,170,96,.6);
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: #d4aa60 !important; }

/* ── Success / Warning ── */
.stSuccess, .stWarning { border-radius: 10px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(212,170,96,.2); border-radius: 2px; }

/* ── Divider ── */
hr { border-color: rgba(212,170,96,.1) !important; }

/* ── Keyframes ── */
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { opacity: .45; }
    50%       { opacity: .65; }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}
.shimmer {
    background: linear-gradient(90deg, rgba(212,170,96,.1) 25%, rgba(212,170,96,.3) 50%, rgba(212,170,96,.1) 75%);
    background-size: 200% auto;
    animation: shimmer 2s linear infinite;
    border-radius: 6px;
}

/* ── Chat ── */
[class*="st-key-user_"], [class*="st-key-bot_"] { border: 1px solid rgba(212,170,96,.12); border-radius: 16px; background: rgba(255,255,255,.028); padding: .9rem 1.2rem; max-width: 760px; width: 88% !important; animation: fadeSlideUp .35s ease both; overflow-wrap: anywhere; }
[class*="st-key-user_"] { margin-left: auto; border-bottom-right-radius: 4px; background: rgba(120,140,220,.08); }
[class*="st-key-bot_"] { margin-right: auto; border-bottom-left-radius: 4px; }
[class*="st-key-bot_"] ul, [class*="st-key-bot_"] ol { padding-left: 1.3rem; }
.msg-time { float: right; font-size: .65rem; opacity: .5; }
.typing span { display: inline-block; width: 7px; height: 7px; margin-right: 5px; border-radius: 50%; background: #d4aa60; animation: blink 1s infinite; }
.typing span:nth-child(2) { animation-delay: .2s; } .typing span:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 50% { opacity: .2; transform: translateY(-3px); } }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: #08080f !important; }
[data-testid="stRadio"] [role="radiogroup"] { flex-wrap: nowrap; overflow-x: auto; }
.st-key-theme { position: fixed; top: .8rem; right: 1rem; z-index: 1000000; width: auto !important; }

/* ── Responsive ── */
@media (max-width: 768px) {
    .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .main-header { padding: 1.5rem 0; }
    .main-title { font-size: 2rem; }
    .main-subtitle { letter-spacing: .1em; font-size: .7rem; }
    .stats-bar { gap: .8rem; margin-bottom: 1.5rem; }
    .stat-label { letter-spacing: .08em; }
    [class*="st-key-user_"], [class*="st-key-bot_"] { width: 96% !important; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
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


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# name: (chat class, key argument, default model, key page, placeholder)
PROVIDERS = {
    "Google Gemini": (ChatGoogleGenerativeAI, "google_api_key", "gemini-3.5-flash-lite", "https://aistudio.google.com/apikey", "AIza…"),
    "Groq": (ChatGroq, "api_key", "openai/gpt-oss-120b", "https://console.groq.com/keys", "gsk_…"),
    "OpenAI": (ChatOpenAI, "api_key", "gpt-6-luna", "https://platform.openai.com/api-keys", "sk-…"),
}


def get_llm(provider, api_key, model):
    cls, key_arg = PROVIDERS[provider][:2]
    # no temperature: several current models reject it
    return cls(model=model.strip(), timeout=60, max_retries=2, **{key_arg: api_key.strip()})


def as_text(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def build_prompt(question, docs, history):
    context = "\n\n".join(d.page_content for d in docs)
    past = "\n".join(f"User: {h[0]}\nLexis: {h[1][:800]}" for h in history[-3:])
    return f"""You are Lexis, a precise and eloquent document intelligence assistant.
Using only the context provided, deliver a thorough, well-structured answer.
Use the earlier conversation only to understand follow-up questions.
If the information is not present in the context, respond with:
"This detail is not available within the uploaded documents."
Never fabricate information.

Earlier conversation:
{past}

Context:
{context}

Question:
{question}"""


def get_keyword_suggestions(llm, question, answer):
    try:
        raw = as_text(llm.invoke(
            "Suggest exactly 6 short follow-up questions (max 7 words each) about a document. "
            f"Return only a JSON array of strings.\nQuestion: {question}\nAnswer: {answer[:600]}"
        ).content)
        found = json.loads(re.search(r"\[.*\]", raw, re.S).group())
        return [str(x) for x in found][:6]
    except Exception:
        return []


def render_message(role, content, key, ts=""):
    label, cls = ("You", "role-user") if role == "user" else ("◈ Lexis", "role-assistant")
    with st.container(key=f"{'user' if role == 'user' else 'bot'}_{key}"):
        st.markdown(f'<span class="response-role {cls}">{label}</span><span class="msg-time">{ts[11:16]}</span>', unsafe_allow_html=True)
        st.markdown(content)


def ask(question):
    st.session_state.pending = question


def regenerate():
    ask(st.session_state.conversation_history.pop()[0])


for key, default in [("conversation_history", []), ("last_keywords", []), ("processed", False), ("db", None), ("pending", None)]:
    st.session_state.setdefault(key, default)

# keep keys and models when switching providers
for name, cfg in PROVIDERS.items():
    st.session_state[f"key_{name}"] = st.session_state.get(f"key_{name}", "")
    st.session_state[f"model_{name}"] = st.session_state.get(f"model_{name}", cfg[2])

if st.toggle("☀ Light", key="theme"):
    st.markdown("""<style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: #f3ebdd !important; color: #3d3428 !important; }
    [data-testid="stSidebar"] { background: #eadfca !important; }
    .main-title, .response-body, [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary, [data-testid="stRadio"] label p { color: #3d3428 !important; }
    .main-title em, .lexis-wordmark, .diamond, .stat-num, .role-assistant, .stButton button p, [data-testid="stLinkButton"] a p, .download-btn { color: #85611f !important; }
    .lexis-tagline, .sidebar-label, .main-subtitle, .stat-label, .query-label, .keywords-title, .empty-text, .role-user { color: #6f614a !important; }
    [class*="st-key-bot_"], [data-testid="stExpander"] { background: #fbf6ec !important; }
    [class*="st-key-user_"] { background: #e6d6b8 !important; }
    input, textarea, [data-testid="stChatInput"] > div, [data-baseweb="input"], [data-testid="stFileUploaderDropzone"], [data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stLinkButton"] a { background: #fbf6ec !important; color: #3d3428 !important; }
    </style>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="lexis-wordmark"><span class="diamond">◈</span> Lexis</div>', unsafe_allow_html=True)
    st.markdown('<div class="lexis-tagline">Document Intelligence Platform</div>', unsafe_allow_html=True)

    with st.expander("API Management"):
        provider = st.radio("Provider", list(PROVIDERS), horizontal=True, key="provider")
        api_key = st.text_input(f"{provider} API key", type="password", key=f"key_{provider}", placeholder=PROVIDERS[provider][4])
        model_name = st.text_input("Model", key=f"model_{provider}")
        st.link_button("Find API key", PROVIDERS[provider][3])
        if st.button("Test connection"):
            if not api_key:
                st.error("Enter an API key first.")
            else:
                try:
                    with st.spinner("Testing…"):
                        get_llm(provider, api_key, model_name).invoke("Reply with OK")
                    st.success(f"Connected to {provider}.")
                except Exception as e:
                    st.error(f"Connection failed: {e}")
    if not api_key:
        st.warning(f"Add your {provider} key under API Management.")

    st.markdown('<div class="sidebar-label">Document Corpus</div>', unsafe_allow_html=True)
    pdf_docs = st.file_uploader("Upload PDF documents", accept_multiple_files=True, type=["pdf"], label_visibility="collapsed")
    col1, col2 = st.columns(2)

    if col1.button("Analyse", type="primary"):
        if not pdf_docs:
            st.error("Please upload at least one PDF.")
        else:
            with st.spinner("Indexing corpus…"):
                chunks = get_text_chunks(get_pdf_text(pdf_docs))
                if chunks:
                    st.session_state.db = FAISS.from_texts(chunks, embedding=get_embeddings())
                    st.session_state.processed = True
            if chunks:
                st.success(f"✦ {len(pdf_docs)} document(s) indexed — {len(chunks)} segments")
            else:
                st.error("No readable text found. Scanned PDFs need OCR first.")

    if col2.button("Clear Session"):
        st.session_state.update(conversation_history=[], last_keywords=[], processed=False, db=None, pending=None)
        st.rerun()

    if st.session_state.conversation_history:
        st.markdown("---")
        st.markdown('<div class="sidebar-label">Export</div>', unsafe_allow_html=True)
        df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Timestamp", "Documents"])
        data = base64.b64encode(df.to_csv(index=False).encode()).decode()
        st.markdown(f'<a class="download-btn" href="data:file/csv;base64,{data}" download="lexis_session.csv">↓ Export Session Log</a>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="main-title">Document <em>Intelligence</em>,<br>Redefined</div>
    <div class="main-subtitle">Semantic analysis · Contextual retrieval · Precision answers</div>
    <div class="header-rule"></div>
</div>
""", unsafe_allow_html=True)

# Stats bar
doc_count = len(pdf_docs) if pdf_docs else 0
q_count = len(st.session_state.conversation_history)
st.markdown(f"""
<div class="stats-bar">
    <div class="stat-item">
        <span class="stat-num">{doc_count}</span>
        <span class="stat-label">Documents Loaded</span>
    </div>
    <div class="stat-item">
        <span class="stat-num">{q_count}</span>
        <span class="stat-label">Queries This Session</span>
    </div>
    <div class="stat-item">
        <span class="stat-num">{'Active' if st.session_state.processed else '—'}</span>
        <span class="stat-label">Index Status</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Conversation ──
history = st.session_state.conversation_history
typed = st.chat_input("Ask about your documents…")
question = typed or st.session_state.pending
st.session_state.pending = None

for i, (q, ans, ts, _) in enumerate(history):
    render_message("user", q, i, ts)
    render_message("assistant", ans, i, ts)

if question:
    if not api_key:
        st.warning(f"Please add your {provider} API key in the sidebar.")
    elif not st.session_state.processed:
        st.warning("Please upload documents and click **Analyse** before submitting a query.")
    else:
        n = len(history)
        render_message("user", question, n)
        live = st.empty()
        live.markdown('<div class="typing"><span></span><span></span><span></span></div>', unsafe_allow_html=True)
        try:
            llm = get_llm(provider, api_key, model_name)
            search = f"{history[-1][0]} {question}" if history else question
            docs = st.session_state.db.similarity_search(search, k=5)
            answer = ""
            for chunk in llm.stream(build_prompt(question, docs, history)):
                answer += as_text(chunk.content)
                if answer:
                    live.markdown(answer + " ▌")
            live.markdown(answer)
        except Exception as e:
            live.empty()
            st.error(f"{provider} request failed: {e}")
            st.button("Retry", on_click=ask, args=(question,))
        else:
            history.append((question, answer, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", ".join(p.name for p in pdf_docs or [])))
            with st.spinner("Generating follow-up suggestions…"):
                st.session_state.last_keywords = get_keyword_suggestions(llm, question, answer)
            st.rerun()

if history and not question:
    with st.expander("Copy last answer"):
        st.code(history[-1][1], language=None, wrap_lines=True)
    st.button("↻ Regenerate", on_click=regenerate)

suggestions = st.session_state.last_keywords
if not suggestions and st.session_state.processed:
    suggestions = ["Summarise the key points", "What are the main findings?", "List important dates and figures"]
if suggestions:
    st.markdown('<div class="keywords-title">◦ Suggested Explorations</div>', unsafe_allow_html=True)
    for i, kw in enumerate(suggestions):
        st.button(kw, key=f"kw_{len(history)}_{i}", on_click=ask, args=(kw,))

# ── Empty state ──
if not st.session_state.conversation_history and not question:
    st.markdown("""
    <div class="empty-state">
        <span class="empty-icon">◈</span>
        <div class="empty-text">
            Upload your documents via the sidebar,<br>
            click <strong>Analyse</strong>, then pose any question<br>
            to unlock the intelligence within your corpus.
        </div>
    </div>
    """, unsafe_allow_html=True)
