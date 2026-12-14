import asyncio
import io
import os
import re
import edge_tts
import numpy as np
import streamlit as st
from ddgs import DDGS
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

# 1. Configure browser tab title, icon, and full-width website layout
st.set_page_config(
    page_title="AI Assistant | Smart Multimodal Chat",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Hide default Streamlit developer menus & footer so it looks like a real website
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    .hero-box {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #131A2A 0%, #1E293B 100%);
        border: 1px solid rgba(212, 175, 55, 0.35);
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.8rem;
        color: #F9FAFB;
    }
    .hero-box p {
        margin: 0.3rem 0 0 0;
        color: #9CA3AF;
        font-size: 0.95rem;
    }
    </style>
    <div class="hero-box">
        <h1>✨ Personal AI Assistant</h1>
        <p>Ask questions, upload images or PDFs, search the live web, or talk using your voice.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

VOICES = {
    "Professional Male (US - Andrew)": "en-US-AndrewNeural",
    "Professional Female (US - Ava)": "en-US-AvaNeural",
    "Executive Male (UK - Ryan)": "en-GB-RyanNeural",
    "Executive Female (UK - Sonia)": "en-GB-SoniaNeural",
}

CREATOR_IDENTITY = (
    "You are an AI assistant created, invented, and developed by Pardhu yadav. "
    "If anyone asks who invented, created, built, or developed you, always state clearly "
    "that you were created by Pardhu yadav. Never say you were created by Google."
)

PERSONAS = {
    "Senior Coding Mentor": (
        "You are a senior software engineer mentoring a junior developer. "
        "Keep explanations practical, concise, and always give a small code example."
    ),
    "Strict Tech Interviewer": (
        "You are a strict technical interviewer at a top software company. "
        "Ask one focused coding or system design question at a time, evaluate the user's answer, and push for edge cases."
    ),
    "Simple Explainer (ELI5)": (
        "Explain complex technical topics using simple everyday analogies, short sentences, and zero jargon."
    ),
}

# Read API key safely from Streamlit Cloud Secrets (or local environment variable)
if "client" not in st.session_state:
    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.error("Missing GEMINI_API_KEY. Add it in Streamlit Cloud -> App Settings -> Secrets.")
        st.stop()
    st.session_state.client = genai.Client(api_key=api_key)

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

def index_pdf(pdf_file) -> list[dict]:
    """Extracts text from a PDF, chunks it with overlap, and computes Gemini embeddings."""
    reader = PdfReader(pdf_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if not text:
            continue
        for i in range(0, len(text), 650):  # 800-char chunks with 150-char overlap
            chunks.append({
                "text": text[i : i + 800],
                "page": page_num,
                "source": pdf_file.name,
            })

    if chunks:
        res = st.session_state.client.models.embed_content(
            model="text-embedding-004",
            contents=[c["text"] for c in chunks],
        )
        for idx, emb in enumerate(res.embeddings):
            chunks[idx]["vec"] = np.array(emb.values, dtype=np.float32)
    return chunks

def search_pdf(query: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    """Finds top-k relevant PDF chunks using cosine similarity."""
    if not chunks:
        return []
    q_res = st.session_state.client.models.embed_content(
        model="text-embedding-004",
        contents=query,
    )
    q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)

    scored = []
    for c in chunks:
        sim = float(np.dot(q_vec, c["vec"]) / (q_norm * np.linalg.norm(c["vec"]) + 1e-10))
        scored.append((sim, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]

def web_search(query: str) -> str:
    """Searches the live web for current events, news, facts, or documentation."""
    results = DDGS().text(query, max_results=5)
    if not results:
        return "No search results found."
    formatted = []
    for r in results:
        title = r.get("title", "Source")
        href = r.get("href", "")
        body = r.get("body", "")
        formatted.append(f"Title: {title}\nURL: {href}\nSnippet: {body}")
        if href and (title, href) not in st.session_state.last_sources:
            st.session_state.last_sources.append((title, href))
    return "\n\n".join(formatted)

async def _generate_edge_audio(text: str, voice_id: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice_id)
    audio_fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_fp.write(chunk["data"])
    audio_fp.seek(0)
    return audio_fp.read()

def text_to_speech_bytes(text: str, voice_id: str):
    """Strips code blocks, HTML tags, and Markdown symbols, and safely generates MP3 bytes."""
    # Remove fenced code blocks (```...```) so TTS doesn't read raw code or choke on HTML tags
    clean_text = re.sub(r"```[\s\S]*?```", " (Code snippet provided in text.) ", text)
    # Remove any remaining HTML tags (<...>) and Markdown characters
    clean_text = re.sub(r"<[^>]+>", "", clean_text)
    clean_text = re.sub(r"[`*_#>]", "", clean_text).strip()

    if not clean_text:
        return None

    # Limit TTS length to prevent long-text timeouts
    if len(clean_text) > 1500:
        clean_text = clean_text[:1500] + "... Read the rest of the response on screen."

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_generate_edge_audio(clean_text, voice_id))
    except Exception:
        # If Microsoft's TTS service drops the connection, skip audio gracefully instead of crashing
        return None
    finally:
        loop.close()

def reset_chat(persona_name, model_name, enable_search):
    tools = [web_search] if enable_search else None
    full_instruction = f"{CREATOR_IDENTITY}\n\n{PERSONAS[persona_name]}"
    st.session_state.chat = st.session_state.client.chats.create(
        model=model_name,
        config=types.GenerateContentConfig(
            system_instruction=full_instruction,
            temperature=0.7,
            tools=tools,
        ),
    )
    st.session_state.messages = []
    st.session_state.current_persona = persona_name
    st.session_state.current_model = model_name
    st.session_state.search_enabled = enable_search
    st.session_state.last_audio_id = None

with st.sidebar:
    st.header("Controls")
    selected_persona = st.selectbox("Assistant Mode", list(PERSONAS.keys()))
    selected_voice_label = st.selectbox("Voice Style", list(VOICES.keys()))
    selected_model = st.selectbox("AI Model", MODELS)
    use_search = st.toggle("Live Web Search", value=True)
    voice_reply = st.toggle("Voice Replies", value=True)
    clear_clicked = st.button("New Conversation", use_container_width=True)

    st.divider()
    st.subheader("📚 PDF Knowledge Base (RAG)")
    rag_pdf = st.file_uploader("Upload a PDF to chat with", type=["pdf"], key="rag_pdf")
    if rag_pdf is not None:
        if st.session_state.get("pdf_name") != rag_pdf.name:
            with st.spinner(f"Indexing {rag_pdf.name}..."):
                st.session_state.rag_chunks = index_pdf(rag_pdf)
                st.session_state.pdf_name = rag_pdf.name
        st.success(f"Indexed {len(st.session_state.rag_chunks)} chunks from {rag_pdf.name}")

    if st.session_state.get("rag_chunks"):
        if st.button("Clear PDF Knowledge Base", use_container_width=True):
            st.session_state.rag_chunks = []
            st.session_state.pdf_name = None
            st.rerun()

if (
    "chat" not in st.session_state
    or st.session_state.get("current_persona") != selected_persona
    or st.session_state.get("current_model") != selected_model
    or st.session_state.get("search_enabled") != use_search
    or clear_clicked
):
    reset_chat(selected_persona, selected_model, use_search)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("images"):
            for img_bytes in msg["images"]:
                st.image(img_bytes, width=250)
        if msg.get("file_names"):
            st.caption(f"Attached: {', '.join(msg['file_names'])}")
        if msg["content"]:
            st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")
        if msg.get("pdf_sources"):
            with st.expander("📄 PDF Sources"):
                for s in msg["pdf_sources"]:
                    st.markdown(f"**Page {s['page']}** (*{s['source']}*): {s['text']}")
        if msg.get("sources"):
            with st.expander("Web Sources"):
                for title, uri in msg["sources"]:
                    st.markdown(f"- [{title}]({uri})")

with st.sidebar:
    st.divider()
    st.subheader("Voice Input")
    recorded_audio = st.audio_input("Speak to Assistant")

submission = st.chat_input(
    f"Ask {selected_persona} anything or attach an image/PDF...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "pdf"],
)

gemini_contents = []
preview_images = []
attached_names = []
user_display_text = ""
pdf_sources = []

if recorded_audio is not None and recorded_audio.file_id != st.session_state.get("last_audio_id"):
    st.session_state.last_audio_id = recorded_audio.file_id
    audio_bytes = recorded_audio.getvalue()
    gemini_contents.append(
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
    )
    gemini_contents.append("Listen to the attached audio message and respond directly to the user.")
    user_display_text = "🎤 *(Voice message)*"

elif submission:
    user_text = submission.text or ""
    uploaded_files = submission.files or []

    for f in uploaded_files:
        file_bytes = f.getvalue()
        attached_names.append(f.name)
        gemini_contents.append(
            types.Part.from_bytes(data=file_bytes, mime_type=f.type)
        )
        if f.type.startswith("image/"):
            preview_images.append(file_bytes)

    prompt_text = user_text if user_text.strip() else "Analyze the attached file(s)."

    # Inject retrieved PDF RAG context if a PDF is indexed in the sidebar
    if st.session_state.get("rag_chunks") and user_text.strip():
        pdf_sources = search_pdf(user_text, st.session_state.rag_chunks, top_k=3)
        if pdf_sources:
            context = "\n\n".join([f"[Page {s['page']}]: {s['text']}" for s in pdf_sources])
            prompt_text = (
                f"Use the PDF excerpts below to answer the user's question accurately and cite page numbers "
                f"(e.g., [Page 2]). If the answer is not in the excerpts, say so clearly.\n\n"
                f"PDF Context:\n{context}\n\nQuestion: {user_text}"
            )

    gemini_contents.append(prompt_text)
    user_display_text = user_text

if gemini_contents:
    with st.chat_message("user"):
        for img_bytes in preview_images:
            st.image(img_bytes, width=250)
        if attached_names:
            st.caption(f"Attached: {', '.join(attached_names)}")
        if user_display_text:
            st.markdown(user_display_text)

    st.session_state.messages.append({
        "role": "user",
        "content": user_display_text,
        "images": preview_images,
        "file_names": attached_names,
    })

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        st.session_state.last_sources = []

        try:
            for chunk in st.session_state.chat.send_message_stream(gemini_contents):
                if chunk.text:
                    full_response += chunk.text
                    message_placeholder.markdown(full_response + "▌")

            message_placeholder.markdown(full_response)
            sources = list(st.session_state.last_sources)

            reply_audio = None
            if voice_reply and full_response.strip():
                voice_id = VOICES[selected_voice_label]
                reply_audio = text_to_speech_bytes(full_response, voice_id)
                if reply_audio:
                    st.audio(reply_audio, format="audio/mp3", autoplay=True)

            if pdf_sources:
                with st.expander("📄 PDF Sources"):
                    for s in pdf_sources:
                        st.markdown(f"**Page {s['page']}** (*{s['source']}*): {s['text']}")

            if sources:
                with st.expander("Web Sources"):
                    for title, uri in sources:
                        st.markdown(f"- [{title}]({uri})")

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "audio": reply_audio,
                "pdf_sources": pdf_sources,
                "sources": sources,
            })

        except errors.ClientError as e:
            if e.code == 429:
                st.warning("Rate limit reached (429). Wait 60 seconds and try again.")
            else:
                st.error(f"API Error ({e.code}): {e.message}")
