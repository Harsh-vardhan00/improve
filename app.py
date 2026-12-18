import streamlit as st
import streamlit.components.v1 as components
from PyPDF2 import PdfReader
import pandas as pd
import os, re, json, html, shutil, asyncio, uuid
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

st.set_page_config(page_title="Lexis · Document Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")

INDEX_ROOT = "faiss_indexes"
MODEL = "gemini-2.5-flash"
KEY_URL = "https://aistudio.google.com/app/apikey"

# ─────────────────────────────────────────────
# THEMES
# ─────────────────────────────────────────────
def _pattern(color, op):
    return ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='72' height='72'%3E"
            f"%3Cg fill='none' stroke='%23{color}' stroke-opacity='{op}' stroke-width='1.2'%3E"
            "%3Ccircle cx='12' cy='14' r='4'/%3E%3Cpath d='M46 10l5 5-5 5-5-5z'/%3E"
            "%3Cpath d='M18 50h8M22 46v8'/%3E%3Cpath d='M52 52q4-6 8 0'/%3E%3C/g%3E%3C/svg%3E\")")

THEMES = {
    "dark": dict(bg="#08080f", panel="#13121d", text="#e8e6e0", muted="rgba(200,185,140,.6)",
                 gold="#d4aa60", line="rgba(212,170,96,.2)", bot="#1b1a28", user="#4a3a1c",
                 inp="#14131f", pat=_pattern("d4aa60", ".1")),
    "light": dict(bg="#f3eee3", panel="#fbf8f1", text="#2b2619", muted="#7a6d52",
                  gold="#9a6f1c", line="rgba(154,111,28,.28)", bot="#ffffff", user="#f1e1b4",
                  inp="#ffffff", pat=_pattern("9a6f1c", ".16")),
}

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;1,400&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family:'DM Sans',sans-serif !important; color:var(--text) !important;
    background-color:var(--bg) !important; background-image:var(--pat) !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none !important; }
header[data-testid="stHeader"] { background:transparent !important; pointer-events:none; }
[data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarHeader"] { display:none !important; }
[data-testid="stSidebarUserContent"] { padding-top:3.6rem !important; }
.block-container { max-width:860px !important; padding-top:4.2rem !important; padding-bottom:7rem !important; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
label, [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] { color:var(--text) !important; }
[data-testid="stSidebar"] { background:var(--panel) !important; border-right:1px solid var(--line) !important; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background:transparent !important; }

/* inputs */
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
    background:var(--inp) !important; color:var(--text) !important;
    border:1px solid var(--line) !important; border-radius:10px !important; }
[data-testid="stChatInput"] { background:var(--inp) !important; border:1px solid var(--line) !important; border-radius:26px !important; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea { background:transparent !important; color:var(--text) !important; }
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
    background:transparent !important; border:1px dashed var(--line) !important; border-radius:12px !important; }
[data-testid="stFileUploader"] * { color:var(--text) !important; }
[data-testid="stPopoverBody"] { background:var(--panel) !important; border:1px solid var(--line) !important; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background:transparent !important; color:var(--gold) !important; border:1px solid var(--line) !important;
    border-radius:10px !important; font-size:.85rem !important; font-weight:500 !important; transition:all .2s; }
.stButton > button:hover { background:rgba(212,170,96,.13) !important; border-color:var(--gold) !important; }
.stButton > button[kind="primary"] { background:rgba(212,170,96,.22) !important; border-color:var(--gold) !important; }

/* top corner buttons */
.st-key-sb_toggle, .st-key-theme_btn, .st-key-info_pop { position:fixed; top:12px; z-index:1000002; width:auto !important; }
.st-key-sb_toggle { left:14px; } .st-key-theme_btn { right:14px; } .st-key-info_pop { right:62px; }
.st-key-sb_toggle button, .st-key-theme_btn button, .st-key-info_pop button {
    width:38px; height:38px; min-height:38px; border-radius:50% !important; padding:0 !important;
    font-size:1.05rem !important; background:var(--panel) !important; }
.st-key-info_pop [data-testid="stIconMaterial"] { display:none !important; }
.st-key-info_pop button { font-family:Georgia,serif !important; font-style:italic; font-weight:700 !important; }

/* start screen */
.hero { text-align:center; margin-top:14vh; }
.hero h1 { font-family:'Playfair Display',serif; font-size:clamp(2rem,5vw,3.2rem); font-weight:600; color:var(--text); line-height:1.15; }
.hero h1 em { color:var(--gold); }
.hero p { color:var(--muted) !important; font-size:.85rem; margin-top:.8rem; letter-spacing:.04em; }
.st-key-center_input { max-width:640px; margin:1.6rem auto 0; }

/* chat header */
.chat-head { display:flex; align-items:center; gap:.75rem; padding:.55rem .9rem; margin-bottom:1rem;
    background:var(--panel); border:1px solid var(--line); border-radius:14px; }
.avatar { width:36px; height:36px; border-radius:50%; background:var(--gold); color:var(--bg);
    display:flex; align-items:center; justify-content:center; font-size:1.1rem; }
.cname { font-weight:500; font-size:.95rem; color:var(--text); }
.cstat { font-size:.72rem; color:var(--muted); }
.cstat.typing { color:var(--gold); font-style:italic; }

/* bubbles */
.row { display:flex; margin:.35rem 0; }
.row.user { justify-content:flex-end; } .row.bot { justify-content:flex-start; }
.bubble { position:relative; max-width:78%; padding:.5rem .75rem .35rem; font-size:.92rem; line-height:1.55;
    color:var(--text); box-shadow:0 1px 2px rgba(0,0,0,.25); word-wrap:break-word; }
.bubble.user { background:var(--user); border-radius:12px 0 12px 12px; margin-right:9px; }
.bubble.bot { background:var(--bot); border-radius:0 12px 12px 12px; margin-left:9px; }
.bubble.user::after, .bubble.bot::after { content:""; position:absolute; top:0; width:0; height:0; border-bottom:10px solid transparent; }
.bubble.user::after { right:-9px; border-left:10px solid var(--user); }
.bubble.bot::after { left:-9px; border-right:10px solid var(--bot); }
.meta { display:block; text-align:right; font-size:.66rem; color:var(--muted); margin-top:.15rem; }
.tick { color:var(--muted); letter-spacing:-2px; margin-left:3px; } .tick.read { color:#4fb3ff; }
.dots span { display:inline-block; width:7px; height:7px; margin:0 2px; border-radius:50%; background:var(--gold); animation:blink 1.2s infinite; }
.dots span:nth-child(2){animation-delay:.2s} .dots span:nth-child(3){animation-delay:.4s}
@keyframes blink { 0%,80%,100%{opacity:.25} 40%{opacity:1} }

/* action rows & suggestions */
[class*="st-key-actrow"] [data-testid="stHorizontalBlock"] { flex-wrap:nowrap !important; gap:.35rem !important; margin-left:9px; }
[class*="st-key-actrow"] [data-testid="stColumn"] { min-width:38px !important; }
[class*="st-key-actrow"] button { padding:.15rem 0 !important; min-height:34px; width:100%; }
.sug-title { font-size:.68rem; letter-spacing:.18em; text-transform:uppercase; color:var(--muted); margin:1rem 0 .4rem 9px; }
[class*="st-key-sug_"] button { border-radius:100px !important; padding:.35rem .95rem !important; text-align:left; margin-left:9px; }
.st-key-stop_btn button { border-radius:100px !important; margin-left:9px; }

/* sidebar bits */
.wordmark { font-family:'Playfair Display',serif; font-size:1.5rem; color:var(--gold); }
.slabel { font-size:.66rem; letter-spacing:.2em; text-transform:uppercase; color:var(--muted); margin:1.2rem 0 .4rem; }
"""

# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
def now():
    return datetime.now().strftime("%H:%M")

def new_chat_obj():
    cid = uuid.uuid4().hex[:8]
    return {"id": cid, "title": "New chat", "messages": [], "pdfs": [], "indexed": False, "suggestions": []}

def init_state():
    ss = st.session_state
    if "chats" not in ss:
        c = new_chat_obj()
        ss.chats = {c["id"]: c}
        ss.current = c["id"]
    for k, v in [("theme", "dark"), ("sidebar_open", True), ("pending", False),
                 ("editing", False), ("partial", None)]:
        ss.setdefault(k, v)

init_state()
ss = st.session_state

def cur():
    return ss.chats[ss.current]

# callbacks ------------------------------------------------------------
def toggle_sidebar(): ss.sidebar_open = not ss.sidebar_open
def toggle_theme(): ss.theme = "light" if ss.theme == "dark" else "dark"

def open_chat(cid):
    ss.current = cid; ss.editing = False; ss.pending = False; ss.close_mobile = True

def new_chat():
    c = new_chat_obj(); ss.chats[c["id"]] = c
    ss.current = c["id"]; ss.editing = False; ss.pending = False; ss.close_mobile = True

def delete_chat(cid):
    ss.chats.pop(cid, None)
    shutil.rmtree(os.path.join(INDEX_ROOT, cid), ignore_errors=True)
    if not ss.chats:
        new_chat()
    elif ss.current == cid:
        ss.current = list(ss.chats)[-1]
    ss.editing = False; ss.pending = False

def send(text):
    chat = cur()
    chat["messages"].append({"role": "user", "content": text, "time": now(), "liked": False})
    chat["suggestions"] = []
    if chat["title"] == "New chat":
        chat["title"] = text[:32] + ("…" if len(text) > 32 else "")
    ss.pending = True; ss.editing = False

def like(i):
    m = cur()["messages"][i]; m["liked"] = not m["liked"]

def regen():
    chat = cur()
    if chat["messages"] and chat["messages"][-1]["role"] == "assistant":
        chat["messages"].pop()
    chat["suggestions"] = []; ss.pending = True

def start_edit():
    chat = cur()
    last = max(i for i, m in enumerate(chat["messages"]) if m["role"] == "user")
    ss.edit_box = chat["messages"][last]["content"]; ss.editing = True

def save_edit():
    chat = cur(); text = ss.get("edit_box", "").strip()
    last = max(i for i, m in enumerate(chat["messages"]) if m["role"] == "user")
    if text:
        chat["messages"] = chat["messages"][:last]
        send(text)
    ss.editing = False

def cancel_edit(): ss.editing = False

# ─────────────────────────────────────────────
# RAG HELPERS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        for page in PdfReader(pdf).pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text

def index_chat(chat, files):
    text = get_pdf_text(files)
    if not text.strip():
        raise ValueError("No readable text found in the PDF(s) (scanned images?).")
    chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).split_text(text)
    db = FAISS.from_texts(chunks, embedding=get_embeddings())
    db.save_local(os.path.join(INDEX_ROOT, chat["id"]))
    chat["pdfs"] = [f.name for f in files]; chat["indexed"] = True
    return len(chunks)

def chunk_text(chunk):
    x = chunk.content
    if isinstance(x, list):
        x = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in x)
    return x

def get_suggestions(api_key, question, answer):
    prompt = f"""Based on this question and answer from a document, suggest exactly 4 short follow-up questions (max 9 words each).
Question: {question}
Answer: {answer[:600]}
Return ONLY a JSON array of 4 strings."""
    try:
        llm = ChatGoogleGenerativeAI(model=MODEL, temperature=0.5, google_api_key=api_key)
        raw = re.sub(r"```json|```", "", chunk_text(llm.invoke(prompt))).strip()
        out = json.loads(raw)
        return [str(s) for s in out][:4] if isinstance(out, list) else []
    except Exception:
        return []

# ─────────────────────────────────────────────
# RENDER HELPERS
# ─────────────────────────────────────────────
def fmt(t):
    t = html.escape(t).replace("$", "&#36;")
    t = re.sub(r"(?m)^\s*[\*\-] ", "• ", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t.replace("\n", "<br>")

def bubble(role, body, time="", ticks=""):
    cls = "user" if role == "user" else "bot"
    return (f'<div class="row {cls}"><div class="bubble {cls}">{body}'
            f'<span class="meta">{time}{ticks}</span></div></div>')

TYPING = '<div class="dots"><span></span><span></span><span></span></div>'

def head_html(status):
    cls = "cstat typing" if status == "typing…" else "cstat"
    return (f'<div class="chat-head"><div class="avatar">◈</div><div>'
            f'<div class="cname">Lexis</div><div class="{cls}">{status}</div></div></div>')

def copy_button(text):
    th = THEMES[ss.theme]
    t = json.dumps(text).replace("</", "<\\/")
    components.html(f"""<style>body{{margin:0}}button{{width:100%;height:34px;border:1px solid {th['gold']}55;
background:transparent;color:{th['gold']};border-radius:10px;cursor:pointer;font-size:15px}}
button:hover{{background:{th['gold']}22}}</style><button id=b title="Copy">⧉</button>
<script>const t={t};const b=document.getElementById('b');b.onclick=async()=>{{try{{await navigator.clipboard.writeText(t)}}
catch(e){{const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}}
b.textContent='✓';setTimeout(()=>b.textContent='⧉',1200)}}</script>""", height=38)

# ─────────────────────────────────────────────
# CSS (theme + sidebar state)
# ─────────────────────────────────────────────
th = THEMES[ss.theme]
vars_css = ":root{" + ";".join(f"--{k}:{v}" for k, v in th.items()) + f";color-scheme:{ss.theme}}}"
SB_OPEN = ("[data-testid='stSidebar']{display:block!important;visibility:visible!important;transform:none!important;"
           "margin-left:0!important;min-width:320px!important;max-width:320px!important;width:320px!important}"
           "@media(max-width:768px){[data-testid='stSidebar']{min-width:86vw!important;max-width:86vw!important;"
           "width:86vw!important;position:fixed!important;z-index:1000001!important}}")
SB_CLOSED = "[data-testid='stSidebar']{display:none!important}"
st.markdown(f"<style>{vars_css}{BASE_CSS}{SB_OPEN if ss.sidebar_open else SB_CLOSED}</style>",
            unsafe_allow_html=True)

# commit a reply that was interrupted by "Stop"
if ss.partial:
    p = ss.partial; ch = ss.chats.get(p["chat"])
    if ch:
        ch["messages"].append({"role": "assistant", "content": (p["text"].strip() or "…") + "\n\n⏹ Stopped",
                               "time": now(), "liked": False})
    ss.partial = None

chat = cur()

# ─────────────────────────────────────────────
# TOP CORNER CONTROLS
# ─────────────────────────────────────────────
st.button("✕" if ss.sidebar_open else "☰", key="sb_toggle", on_click=toggle_sidebar, help="Open / close sidebar")
st.button("☀" if ss.theme == "dark" else "☾", key="theme_btn", on_click=toggle_theme, help="Switch theme")
with st.container(key="info_pop"):
    with st.popover("i", help="Find your API key"):
        st.markdown(f"**Find your Google AI API key**\n\n1. Open [Google AI Studio → API keys]({KEY_URL})\n"
                    "2. Sign in and click **Create API key**\n3. Copy it and paste it into the **API key** box in the sidebar.")

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="wordmark">◈ Lexis</div>', unsafe_allow_html=True)
    st.button("＋  New chat", key="new_chat", on_click=new_chat, use_container_width=True)
    query = st.text_input("Search chats", key="chat_search", placeholder="🔍 Search chats…", label_visibility="collapsed")
    with st.container(height=230, border=False):
        for c in reversed(list(ss.chats.values())):
            hay = (c["title"] + " " + " ".join(m["content"] for m in c["messages"])).lower()
            if query and query.lower() not in hay:
                continue
            a, b = st.columns([5, 1])
            a.button(c["title"], key=f"open_{c['id']}", on_click=open_chat, args=(c["id"],),
                     type="primary" if c["id"] == ss.current else "secondary", use_container_width=True)
            b.button("✕", key=f"del_{c['id']}", on_click=delete_chat, args=(c["id"],), help="Delete chat")

    st.markdown('<div class="slabel">API key</div>', unsafe_allow_html=True)
    api_key = st.text_input("Google AI API key", type="password", key="api_key",
                            placeholder="AIza…", label_visibility="collapsed")

    st.markdown('<div class="slabel">PDFs for this chat</div>', unsafe_allow_html=True)
    pdf_docs = st.file_uploader("PDFs", accept_multiple_files=True, type=["pdf"],
                                key=f"up_{chat['id']}", label_visibility="collapsed")
    if chat["indexed"]:
        st.caption("✦ Indexed: " + ", ".join(chat["pdfs"]))
    if st.button("Analyse PDFs", type="primary", use_container_width=True):
        if not pdf_docs:
            st.error("Please attach at least one PDF.")
        else:
            try:
                with st.spinner("Indexing…"):
                    n = index_chat(chat, pdf_docs)
                st.success(f"✦ {len(pdf_docs)} PDF(s) indexed — {n} segments")
            except Exception as e:
                st.error(str(e))

    pairs = [(m["content"], chat["messages"][i + 1]["content"]) for i, m in enumerate(chat["messages"][:-1])
             if m["role"] == "user" and chat["messages"][i + 1]["role"] == "assistant"]
    if pairs:
        st.download_button("↓ Export chat (CSV)", pd.DataFrame(pairs, columns=["Question", "Answer"]).to_csv(index=False),
                           file_name="lexis_chat.csv", mime="text/csv", use_container_width=True)

# close the sidebar after picking a chat on mobile only
if ss.pop("close_mobile", False) and ss.sidebar_open:
    components.html("<script>if(window.parent.innerWidth<=768){const b=window.parent.document"
                    ".querySelector('.st-key-sb_toggle button');if(b)b.click();}</script>", height=0)

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
msgs = chat["messages"]
PLACEHOLDER = "Ask anything about your document…"
prompt = None
head_ph = st.empty()

if not msgs:
    note = "" if (chat["indexed"] or pdf_docs) else "Attach a PDF from the sidebar (☰) to get started."
    st.markdown(f'<div class="hero"><h1>Chat with your <em>documents</em></h1><p>{note}</p></div>',
                unsafe_allow_html=True)
    with st.container(key="center_input"):
        prompt = st.chat_input(PLACEHOLDER, key="chat_in")
else:
    head_ph.markdown(head_html("online"), unsafe_allow_html=True)
    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)

    for i, m in enumerate(msgs):
        if m["role"] == "user":
            if ss.editing and i == last_user:
                st.text_area("Edit your message", key="edit_box", label_visibility="collapsed")
                c1, c2, _ = st.columns([1, 1, 4])
                c1.button("Save & resend", key="edit_save", on_click=save_edit, type="primary")
                c2.button("Cancel", key="edit_cancel", on_click=cancel_edit)
                continue
            read = i + 1 < len(msgs)
            ticks = f'<span class="tick{" read" if read else ""}"> {"✓✓" if read else "✓"}</span>'
            st.markdown(bubble("user", fmt(m["content"]), m["time"], ticks), unsafe_allow_html=True)
            if i == last_user and not ss.pending:
                with st.container(key="actrow_edit"):
                    st.button("✎ Edit", key="edit_btn", on_click=start_edit)
        else:
            st.markdown(bubble("bot", fmt(m["content"]), m["time"]), unsafe_allow_html=True)
            with st.container(key=f"actrow_{i}"):
                cols = st.columns([1, 1, 1, 6])
                with cols[0]:
                    copy_button(m["content"])
                cols[1].button("👍", key=f"like_{i}", on_click=like, args=(i,),
                               type="primary" if m["liked"] else "secondary", help="Good answer")
                if i == len(msgs) - 1:
                    cols[2].button("↻", key=f"regen_{i}", on_click=regen, help="Regenerate")

    if chat["suggestions"] and not ss.pending and not ss.editing:
        st.markdown('<div class="sug-title">◦ Suggested follow-ups</div>', unsafe_allow_html=True)
        for j, s in enumerate(chat["suggestions"]):
            st.button(s, key=f"sug_{j}", on_click=send, args=(s,))

    prompt = st.chat_input(PLACEHOLDER, key="chat_in")

# new message typed in the box
if prompt:
    send(prompt)
    st.rerun()

# ─────────────────────────────────────────────
# GENERATE A REPLY
# ─────────────────────────────────────────────
def bot_reply(text):
    chat["messages"].append({"role": "assistant", "content": text, "time": now(), "liked": False})
    chat["suggestions"] = []

if ss.pending and msgs and msgs[-1]["role"] == "user":
    ss.pending = False          # cleared first so pressing Stop never restarts the reply
    question = msgs[-1]["content"]

    if not api_key:
        bot_reply("🔑 I need a Google AI API key first. Paste it into the sidebar — tap the round **i** button "
                  "at the top right if you need help finding one.")
        ss.sidebar_open = True; st.rerun()
    if not pdf_docs and not chat["indexed"]:
        bot_reply("📎 This chat has no PDF yet. Please attach one in the sidebar and I'll answer from it.")
        ss.sidebar_open = True; st.rerun()

    head_ph.markdown(head_html("typing…"), unsafe_allow_html=True)
    live = st.empty()
    live.markdown(bubble("bot", TYPING), unsafe_allow_html=True)
    stop_ph = st.empty()
    with stop_ph:
        st.button("■ Stop generating", key="stop_btn")

    try:
        names = [f.name for f in pdf_docs] if pdf_docs else []
        path = os.path.join(INDEX_ROOT, chat["id"])
        if (pdf_docs and chat["pdfs"] != names) or not os.path.isdir(path):
            if not pdf_docs:
                raise ValueError("The saved index for this chat is gone — please attach the PDF again.")
            index_chat(chat, pdf_docs)
        db = FAISS.load_local(path, get_embeddings(), allow_dangerous_deserialization=True)
        context = "\n\n".join(d.page_content for d in db.similarity_search(question, k=5))
        history = "\n".join(f"{'User' if m['role'] == 'user' else 'Lexis'}: {m['content']}" for m in msgs[-7:-1])
        full_prompt = f"""You are Lexis, a precise and friendly document assistant.
Using only the context below, answer clearly and concisely. If the answer is not in the context, say:
"This detail is not available within the uploaded documents." Never fabricate information.

Earlier conversation:
{history or '(none)'}

Context:
{context}

Question: {question}
Answer:"""
        llm = ChatGoogleGenerativeAI(model=MODEL, temperature=0.3, google_api_key=api_key)
        acc = ""
        ss.partial = {"chat": chat["id"], "text": ""}
        for ch in llm.stream(full_prompt):
            acc += chunk_text(ch)
            ss.partial["text"] = acc
            live.markdown(bubble("bot", fmt(acc) + " ▌"), unsafe_allow_html=True)
    except Exception as e:
        ss.partial = None
        bot_reply(f"⚠️ Something went wrong: {e}")
        st.rerun()

    bot_reply(acc.strip() or "…")
    ss.partial = None
    stop_ph.empty()
    chat["suggestions"] = get_suggestions(api_key, question, acc)
    st.rerun()
