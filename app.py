
import os
import uuid
from io import BytesIO

import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="My AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# AI CONFIGURATION
# =========================================================

SYSTEM_PROMPT = """
You are My AI Assistant.
Give helpful, accurate and understandable answers.
Use simple language, examples and headings when useful.
Answer the user's question directly.
"""

GEMINI_MODEL = "gemini-2.5-flash"


# =========================================================
# API KEY
# =========================================================

def get_gemini_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key = ""

    if not key:
        key = os.environ.get("GEMINI_API_KEY", "")

    return str(key).strip()


GEMINI_API_KEY = get_gemini_key()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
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
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat" not in st.session_state:
    st.session_state.active_chat = None

if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = False


# =========================================================
# CHAT FUNCTIONS
# =========================================================

def new_chat():
    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": [],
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


# =========================================================
# GEMINI AI RESPONSE
# =========================================================

def generate_ai_response(messages):

    api_key = get_gemini_key()

    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. "
            "Add GEMINI_API_KEY in Streamlit Secrets."
        )

    client = genai.Client(
        api_key=api_key
    )

    contents = []

    for message in messages:

        role = (
            "user"
            if message["role"] == "user"
            else "model"
        )

        contents.append({
            "role": role,
            "parts": [
                {"text": message["content"]}
            ],
        })

    if not contents:
        raise RuntimeError("No messages to send.")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=2048,
            temperature=0.7,
        ),
    )

    answer = getattr(response, "text", None)

    if answer and answer.strip():
        return answer.strip()

    details = []

    prompt_feedback = getattr(
        response, "prompt_feedback", None
    )

    candidates = getattr(
        response, "candidates", None
    )

    if prompt_feedback:
        details.append(
            f"Prompt feedback: {prompt_feedback}"
        )

    if candidates:
        for candidate in candidates:
            reason = getattr(
                candidate, "finish_reason", None
            )

            if reason:
                details.append(
                    f"Finish reason: {reason}"
                )

    extra = (
        "\n".join(details)
        if details
        else "Gemini returned no text."
    )

    raise RuntimeError(
        f"Gemini did not return a response. {extra}"
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🤖 My AI Assistant")

    st.caption("Your personal AI assistant")

    st.divider()

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):

        new_chat()
        st.rerun()

    st.divider()

    st.markdown("### Chat History")

    chat_ids = list(
        st.session_state.chats.keys()
    )

    chat_ids.reverse()

    for chat_id in chat_ids:

        title = st.session_state.chats[
            chat_id
        ]["title"]

        if len(title) > 30:
            title = title[:30] + "..."

        button_label = (
            ("● " if chat_id == st.session_state.active_chat else "")
            + title
        )

        if st.button(
            button_label,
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
        st.success("AI Model: Gemini")
    else:
        st.error("Gemini API key missing")

    st.caption("Model: " + GEMINI_MODEL)

    st.divider()

    if st.button(
        "🗑️ Clear Current Chat",
        use_container_width=True
    ):

        chat = get_active_chat()

        chat["messages"] = []
        chat["title"] = "New Chat"

        st.rerun()

    st.divider()

    st.caption("Built with Python and Streamlit")


# =========================================================
# MAIN CHAT
# =========================================================

chat = get_active_chat()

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


# =========================================================
# DISPLAY PREVIOUS MESSAGES
# =========================================================

for message in chat["messages"]:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            st.markdown("🤖 **AI Assistant**")

        st.markdown(message["content"])


# =========================================================
# MESSAGE INPUT
# =========================================================

prompt = st.chat_input(
    "Message My AI Assistant..."
)


# =========================================================
# PROCESS USER QUESTION
# =========================================================

if prompt:

    chat = get_active_chat()

    chat["messages"].append({
        "role": "user",
        "content": prompt,
    })

    if chat["title"] == "New Chat":
        chat["title"] = prompt[:35]

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        st.markdown("🤖 **AI Assistant**")

        try:

            with st.spinner("Thinking..."):

                answer = generate_ai_response(
                    chat["messages"]
                )

            st.markdown(answer)

            chat["messages"].append({
                "role": "assistant",
                "content": answer,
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

                except Exception as voice_error:

                    st.info(
                        "Voice response unavailable: "
                        + str(voice_error)
                    )

        except Exception as error:

            st.error("Unable to generate a response.")

            st.warning(
                "Please check your Gemini API key, "
                "model access, API quota and internet connection."
            )

            st.code(
                f"{type(error).__name__}: {error}"
            )


# END OF APP
