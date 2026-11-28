
import streamlit as st
import ollama
import os
from google import genai
from google.genai import types
from gtts import gTTS
from io import BytesIO
from datetime import datetime
import uuid

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="My AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

SYSTEM_PROMPT = """
You are My AI Assistant.
Give helpful, accurate and understandable answers.
Use simple language, examples and headings when useful.
"""

GEMINI_MODEL = "gemini-3.8-flash"
OLLAMA_MODEL = "llama3.2:1b"

# ==========================================
# API KEY
# ==========================================

def get_gemini_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return os.environ.get("GEMINI_API_KEY", "")


GEMINI_API_KEY = get_gemini_key()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #ffffff !important;
    color: #202123 !important;
}

[data-testid="stHeader"] {
    background: #ffffff !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 950px !important;
    padding-top: 35px !important;
    padding-bottom: 100px !important;
}

section[data-testid="stSidebar"] {
    background: #f7f7f8 !important;
    border-right: 1px solid #e5e5e5;
}

section[data-testid="stSidebar"] * {
    color: #202123 !important;
}

h1, h2, h3, p, li, label {
    color: #202123 !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong {
    color: #202123 !important;
    opacity: 1 !important;
}

.welcome {
    text-align: center;
    padding-top: 100px;
    padding-bottom: 35px;
}

.welcome h1 {
    font-size: 36px;
    font-weight: 650;
    color: #202123 !important;
}

.welcome p {
    color: #777777 !important;
    font-size: 19px;
}

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 12px 0 !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #202123 !important;
    font-size: 16px !important;
    line-height: 1.7 !important;
    opacity: 1 !important;
}

[data-testid="stBottom"] {
    background: #ffffff !important;
    border-top: 1px solid #eeeeee !important;
}

[data-testid="stBottomBlockContainer"] {
    background: #ffffff !important;
    max-width: 950px !important;
    padding: 12px 15px 18px !important;
}

[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1px solid #d9d9e3 !important;
    border-radius: 25px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
}

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus {
    background: #ffffff !important;
    color: #202123 !important;
    -webkit-text-fill-color: #202123 !important;
    caret-color: #202123 !important;
    font-size: 16px !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #777777 !important;
    -webkit-text-fill-color: #777777 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] button {
    background: #202123 !important;
    color: white !important;
    border-radius: 50% !important;
}

section[data-testid="stSidebar"] .stButton button {
    background: transparent !important;
    border: none !important;
    color: #202123 !important;
    text-align: left !important;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #e5e5e5 !important;
}

hr {
    border-color: #e5e5e5 !important;
}

@media(max-width: 700px) {
    .welcome {
        padding-top: 55px;
    }

    .welcome h1 {
        font-size: 28px;
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat" not in st.session_state:
    st.session_state.active_chat = None

if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = False


# ==========================================
# CHAT FUNCTIONS
# ==========================================

def new_chat():
    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.active_chat = chat_id


def get_active_chat():

    if (
        st.session_state.active_chat is None
        or st.session_state.active_chat not in st.session_state.chats
    ):
        new_chat()

    return st.session_state.chats[
        st.session_state.active_chat
    ]


# ==========================================
# AI RESPONSE FUNCTION
# ==========================================

def generate_ai_response(messages):

    # ONLINE VERSION - GEMINI

    if GEMINI_API_KEY:

        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        contents = []

        for message in messages:

            contents.append({
                "role": (
                    "user"
                    if message["role"] == "user"
                    else "model"
                ),
                "parts": [
                    {"text": message["content"]}
                ]
            })

        try:

            response = client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1024
                )
            )

            for chunk in response:

                if chunk.text:
                    yield chunk.text

        finally:
            client.close()

    # WINDOWS VERSION - OLLAMA

    else:

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                *messages
            ],
            stream=True,
            options={
                "num_predict": 1024
            }
        )

        for chunk in response:

            content = chunk["message"]["content"]

            if content:
                yield content


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🤖 My AI Assistant")

    st.caption("Your personal AI assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        new_chat()
        st.rerun()

    st.divider()

    st.markdown("### Chat History")

    chat_ids = list(st.session_state.chats.keys())
    chat_ids.reverse()

    for chat_id in chat_ids:

        title = st.session_state.chats[chat_id]["title"]

        if len(title) > 30:
            title = title[:30] + "..."

        if st.button(
            ("● " if chat_id == st.session_state.active_chat else "")
            + title,
            key="history_" + chat_id,
            use_container_width=True
        ):

            st.session_state.active_chat = chat_id
            st.rerun()

    st.divider()

    st.markdown("### ⚙️ Settings")

    st.session_state.voice_enabled = st.toggle(
        "🔊 Voice Responses",
        value=st.session_state.voice_enabled
    )

    if GEMINI_API_KEY:
        st.caption("AI Model: Gemini")
    else:
        st.caption("AI Model: Ollama llama3.2:1b")

    st.divider()

    if st.button("🗑️ Clear Current Chat", use_container_width=True):

        chat = get_active_chat()
        chat["messages"] = []
        chat["title"] = "New Chat"

        st.rerun()

    st.divider()

    st.caption("Built with Python and Streamlit")


# ==========================================
# MAIN CHAT
# ==========================================

chat = get_active_chat()

# WELCOME SCREEN

if not chat["messages"]:

    st.markdown(
        """
        <div class="welcome">
            <h1>Hello! 👋</h1>
            <p>How can I help you today?</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# DISPLAY PREVIOUS MESSAGES

for message in chat["messages"]:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            st.markdown("🤖 **AI Assistant**")

        st.markdown(message["content"])


# ==========================================
# BOTTOM MESSAGE INPUT
# ==========================================

prompt = st.chat_input(
    "Message My AI Assistant..."
)


# ==========================================
# PROCESS USER QUESTION
# ==========================================

if prompt:

    chat = get_active_chat()

    chat["messages"].append({
        "role": "user",
        "content": prompt
    })

    if chat["title"] == "New Chat":
        chat["title"] = prompt[:35]

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Thinking..."):

                answer = st.write_stream(
                    generate_ai_response(
                        chat["messages"]
                    )
                )

            if answer and answer.strip():

                chat["messages"].append({
                    "role": "assistant",
                    "content": answer
                })

                # VOICE RESPONSE

                if st.session_state.voice_enabled:

                    try:

                        audio_buffer = BytesIO()

                        tts = gTTS(
                            text=answer,
                            lang="en"
                        )

                        tts.write_to_fp(audio_buffer)
                        audio_buffer.seek(0)

                        st.audio(
                            audio_buffer,
                            format="audio/mp3"
                        )

                    except Exception:
                        st.info("Voice response unavailable.")

        except Exception as e:

            st.error("Unable to generate a response.")

            if GEMINI_API_KEY:
                st.info("Check your Gemini API key and model access.")
            else:
                st.info(
                    "Make sure Ollama is running and "
                    "llama3.2:1b is installed."
                )

            st.code(str(e))

    st.rerun()
