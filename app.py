import os, re, json, uuid
from datetime import datetime
import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="Lexis · Document Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="auto")

# name: (icon, env var, default model)
PROVIDERS = {
    "Google Gemini": ("✦", "GOOGLE_API_KEY", "gemini-2.5-flash"),
    "Groq": ("⚡", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "OpenAI": ("◎", "OPENAI_API_KEY", "gpt-4o-mini"),
}
ss = st.session_state
for k, v in {"chats": {}, "cid": None, "pending": None, "store": None, "sig": None,
             "api_keys": {}, "models": {}, "status": {}, "off": set(), "notice": None}.items():
    ss.setdefault(k, v)

# ── Conversations ──
def new_chat():
    cid = uuid.uuid4().hex
    ss.chats[cid] = {"title": "New chat", "messages": []}
    ss.cid, ss.pending = cid, None

def delete_chat(cid):
    ss.chats.pop(cid, None)
    if ss.chats:
        ss.cid = list(ss.chats)[-1]
    else:
        new_chat()

def clear_chats():
    ss.chats = {}
    new_chat()

if ss.cid not in ss.chats:
    new_chat()

def message(role, content, **extra):
    return {"id": uuid.uuid4().hex, "role": role, "content": content,
            "time": datetime.now().strftime("%H:%M"), **extra}

def queue(question, add_user=True):
    if question and not ss.pending:
        ss.pending = (question, add_user)

# ── Providers ──
def get_key(name):
    if name in ss.off:
        return ""
    env = PROVIDERS[name][1]
    if ss.api_keys.get(name):
        return ss.api_keys[name]
    try:
        return st.secrets.get(env) or os.getenv(env, "")
    except Exception:
        return os.getenv(env, "")

def get_model(name):
    return ss.models.get(name) or PROVIDERS[name][2]

def stream_llm(name, prompt):
    key, model = get_key(name), get_model(name)
    if name == "Google Gemini":
        llm = ChatGoogleGenerativeAI(model=model, temperature=0.3, google_api_key=key)
        for chunk in llm.stream(prompt):
            yield chunk.content
        return
    if name == "Groq":
        from groq import Groq as Client
    else:
        from openai import OpenAI as Client
    for chunk in Client(api_key=key).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], stream=True):
        if chunk.choices:
            yield chunk.choices[0].delta.content or ""

def classify(error):
    # Never display raw provider errors: they can echo credentials.
    text = str(error).lower()
    bad = ("api key", "api_key", "401", "unauthorized", "permission", "403")
    return "Invalid API Key" if any(b in text for b in bad) else "Connection Failed"

def check(name):
    if not get_key(name):
        ss.status[name] = "Not Configured"
        return
    try:
        "".join(stream_llm(name, "Reply with the word OK."))
        ss.status[name] = "Connected"
    except Exception as e:
        ss.status[name] = classify(e)

# ── RAG pipeline ──
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_store(files):
    text = ""
    for f in files:
        f.seek(0)
        text += "".join(p.extract_text() or "" for p in PdfReader(f).pages)
    chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).split_text(text)
    if not chunks:
        raise ValueError("No extractable text")
    return FAISS.from_texts(chunks, embedding=get_embeddings()), len(chunks)

PROMPT = """You are Lexis, a precise and eloquent document intelligence assistant.
Using only the context provided, deliver a thorough, well-structured answer.
If the information is not present in the context, respond with:
"This detail is not available within the uploaded documents."
Never fabricate information. Use the conversation only to understand follow-ups.

Context:
{context}

Conversation:
{history}

Question:
{question}

Provide a clear, detailed, and professionally worded answer:"""

def suggestions(name, question, answer, context):
    prompt = ("Suggest 4 short follow-up questions (max 9 words) answerable from the excerpt. "
              f"Return only a JSON array of strings.\nQuestion: {question}\n"
              f"Answer: {answer[:600]}\nExcerpt: {context[:1500]}")
    try:
        raw = "".join(stream_llm(name, prompt))
        items = json.loads(re.search(r"\[.*\]", raw, re.S).group())
        return list(dict.fromkeys(str(i) for i in items))[:4]
    except Exception:
        return []

# ── Top bar and theme ──
_, c_api, c_theme = st.columns([5, 3, 2])
dark = c_theme.toggle("🌙 Dark", key="dark")
name = ss.get("provider", "Google Gemini")
with c_api.popover("API Providers", use_container_width=True):
    name = st.radio("Provider", list(PROVIDERS), key="provider", horizontal=True,
                    format_func=lambda n: f"{PROVIDERS[n][0]} {n}")
    st.text_input("Model", value=get_model(name), key=f"model_{name}",
                  on_change=lambda n=name: (ss.models.update({n: ss[f"model_{n}"].strip()}), ss.status.pop(n, None)))
    with st.form(f"form_{name}", clear_on_submit=True):
        new_key = st.text_input(f"{name} API key", type="password",
                                placeholder="Leave blank to keep current key")
        save = st.form_submit_button("Save & test connection")
    if save:
        if new_key.strip():
            ss.api_keys[name] = new_key.strip()
        ss.off.discard(name)
        with st.spinner("Testing…"):
            check(name)
    if st.button("Disconnect", disabled=not get_key(name)):
        ss.api_keys.pop(name, None)
        ss.off.add(name)
        ss.status.pop(name, None)
        st.rerun()
    default = "Key set, not tested" if get_key(name) else "Not Configured"
    st.caption(f"Status: **{ss.status.get(name, default)}**")

bg, panel, text, border, button = (
    ("#17181a", "#222427", "#e8e6e3", "#35383d", "#303338") if dark
    else ("#faf6ee", "#f2eadb", "#2b2a28", "#ded2bc", "#e8dcc5"))
st.markdown(f"""<style>
.stApp, header[data-testid="stHeader"], [data-testid="stBottom"] > div {{background:{bg}; color:{text};}}
[data-testid="stSidebar"], [data-testid="stPopoverBody"], [data-testid="stChatMessage"],
[data-testid="stForm"], [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"],
pre, code {{background:{panel} !important; color:{text} !important; border-color:{border} !important;}}
.stApp :is(p, label, h1, h2, h3, li, td, th, small, span, svg) {{color:{text};}}
[data-testid="stPopoverBody"] :is(p, label, span) {{color:{text};}}
.stApp button, [data-testid="stPopoverBody"] button {{background:{button}; color:{text}; border:1px solid {border}; min-height:2.5rem;}}
.stApp button:hover {{filter:brightness(1.1); border-color:{text};}}
input, textarea, [data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stChatInput"] > div
  {{background:{panel} !important; color:{text} !important; border-color:{border} !important;}}
.stApp, .stApp * {{transition:background-color .25s, color .25s, border-color .25s;}}
[data-testid="stChatMessage"] {{border-radius:18px; padding:.8rem 1rem; max-width:88%; animation:in .25s ease;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{margin-left:auto; flex-direction:row-reverse; background:{button} !important;}}
[role="radiogroup"] {{flex-wrap:nowrap; overflow-x:auto;}}
[data-testid="stHorizontalBlock"]:has([data-testid="stPopover"]) {{flex-wrap:nowrap;}}
[data-testid="stHorizontalBlock"]:has([data-testid="stPopover"]) > div {{min-width:0;}}
@keyframes in {{from {{opacity:0; transform:translateY(8px);}}}}
</style>""", unsafe_allow_html=True)

# ── Sidebar (native collapse/expand; drawer on mobile) ──
with st.sidebar:
    st.title("◈ Lexis")
    st.button("＋ New Chat", on_click=new_chat, use_container_width=True)
    files = st.file_uploader("Documents (PDF)", type=["pdf"], accept_multiple_files=True)
    sig = tuple((f.name, f.size) for f in files)
    if ss.store and sig != ss.sig:
        ss.store = None  # documents added or removed: never answer from a stale index
    if st.button("Analyse", disabled=not files, type="primary"):
        try:
            with st.spinner("Indexing corpus…"):
                ss.store, count = build_store(files)
            ss.sig = sig
            st.success(f"{len(files)} document(s), {count} segments")
        except Exception:
            st.error("Could not index. Scanned or protected PDFs have no readable text.")
    st.caption("Status: indexed" if ss.store else "Status: not indexed")

    st.subheader("Conversations")
    for cid, chat in reversed(list(ss.chats.items())):
        a, b = st.columns([5, 1])
        if a.button(("● " if cid == ss.cid else "") + chat["title"], key=f"o{cid}", use_container_width=True):
            ss.cid, ss.pending = cid, None
            st.rerun()
        b.button("✕", key=f"d{cid}", on_click=delete_chat, args=(cid,), help="Delete")
    chat = ss.chats[ss.cid]
    with st.expander("Manage"):
        title = st.text_input("Rename", value=chat["title"], key=f"t{ss.cid}")
        if st.button("Save name") and title.strip():
            chat["title"] = title.strip()
            st.rerun()
        sure = st.checkbox("Confirm clearing all")
        st.button("Clear all conversations", disabled=not sure, on_click=clear_chats)
        st.button("Clear this conversation", on_click=chat["messages"].clear)
    if chat["messages"]:
        st.download_button("↓ Export chat", pd.DataFrame(chat["messages"])[["role", "content", "time"]]
                           .to_csv(index=False), "lexis_chat.csv", "text/csv")

# ── Chat ──
msgs = chat["messages"]
busy = ss.pending is not None
st.header("Document Intelligence")
st.caption(f"{PROVIDERS[name][0]} {name} · {get_model(name)}"
           + (" · " + ", ".join(f.name for f in files) if files else ""))
if not msgs and not busy:
    st.info("Upload PDFs in the sidebar, click Analyse, then ask a question."
            if not ss.store else "Your documents are ready. Ask a question.")

for m in msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"] or "_Stopped._")
        st.caption(m["time"])
        with st.popover("Copy"):
            st.code(m["content"], language=None, wrap_lines=True)

if ss.notice:
    st.error(ss.notice)
    ss.notice = None

if msgs and not busy and msgs[-1]["role"] == "assistant":
    last = msgs[-1]
    for i, s in enumerate(last.get("suggestions", [])):
        st.button(s, key=f"s{last['id']}{i}", on_click=queue, args=(s,))
    if st.button("↻ Regenerate"):
        msgs.pop()
        queue(msgs[-1]["content"], add_user=False)
        st.rerun()

st.chat_input("Ask about your documents…", key="box", disabled=busy,
              on_submit=lambda: queue(ss.box))

if busy:
    question, add_user = ss.pending
    ss.pending = None  # consumed once, so reruns never resend it
    if not ss.store:
        ss.notice = "Upload your PDFs and click Analyse first."
    elif not get_key(name):
        ss.notice = f"Add a {name} API key under API Providers."
    if ss.notice:
        st.rerun()
    history = "\n".join(f"{m['role']}: {m['content'][:500]}"
                        for m in (msgs if add_user else msgs[:-1])[-6:] if not m.get("error"))
    previous = next((m["content"] for m in reversed(msgs if add_user else msgs[:-1])
                     if m["role"] == "user"), "")
    if add_user:
        if not msgs:
            chat["title"] = question[:32]
        msgs.append(message("user", question))
        with st.chat_message("user"):
            st.markdown(question)
    reply = message("assistant", "")
    msgs.append(reply)
    with st.chat_message("assistant"):
        st.button("■ Stop generating")  # any click reruns and interrupts; partial text is kept
        out = st.empty()
        out.markdown("_Lexis is thinking…_")
        try:
            docs = ss.store.similarity_search(f"{previous}\n{question}", k=5)
            context = "\n\n".join(d.page_content for d in docs)
            for part in stream_llm(name, PROMPT.format(context=context, history=history, question=question)):
                reply["content"] += part
                out.markdown(reply["content"] + " ▌")
            ss.status[name] = "Connected"
            out.markdown(reply["content"])
            with st.spinner("Suggesting follow-ups…"):
                reply["suggestions"] = suggestions(name, question, reply["content"], context)
        except Exception as e:
            ss.status[name] = classify(e)
            reply.update(content=f"⚠️ {ss.status[name]}. Check the key and model name under API Providers, then Regenerate.", error=True)
    st.rerun()
