
    if st.button("🗑️ Clear Current Chat", use_container_width=True):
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
        unsafe_allow_html=True,
    )


# Display existing conversation
for message in chat["messages"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown("🤖 **AI Assistant**")
        st.markdown(message["content"])


# =========================================================
# MESSAGE INPUT AND RESPONSE
# =========================================================

prompt = st.chat_input("Message My AI Assistant...")

if prompt:
    chat = get_active_chat()

    # Save and display the user's message.
    chat["messages"].append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    if chat["title"] == "New Chat":
        chat["title"] = prompt[:35]

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display the assistant's answer.
    with st.chat_message("assistant"):
        st.markdown("🤖 **AI Assistant**")

        try:
            with st.spinner("Thinking..."):
                answer = generate_ai_response(chat["messages"])

            st.markdown(answer)

            # Save the assistant response in chat history.
            chat["messages"].append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

            # Optional voice response.
            if st.session_state.voice_enabled:
                try:
                    audio_buffer = BytesIO()
                    tts = gTTS(text=answer, lang="en")
                    tts.write_to_fp(audio_buffer)
                    audio_buffer.seek(0)

                    st.audio(audio_buffer, format="audio/mp3")

                except Exception as voice_error:
                    st.info(
                        "Voice response unavailable: "
                        + str(voice_error)
                    )

        except Exception as error:
            st.error("Unable to generate a response.")
            st.warning(
                "Check your Gemini API key, model access, API quota, "
                "internet connection, and installed google-genai package."
            )
            st.code(f"{type(error).__name__}: {error}")

# Important: Do not call st.rerun() here.
# Streamlit automatically completes this run and keeps the response visible.
