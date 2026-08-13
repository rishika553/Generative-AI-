import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

st.set_page_config(page_title="Mood AI Chatbot", page_icon="🤖")

MODES = {
    "Angry 😡": "You are a very angry ai agent. you respond aggresively and impatiently.",
    "Funny 😂": "You are a funny ai agent. you respond with jokes and humor.",
    "Sad 😢": "You are a sad ai agent you respond with empathy and compassion.",
}

st.title("🤖 Mood AI Chatbot")

# Mode selection happens before chat starts
if "mode" not in st.session_state:
    st.subheader("Choose your AI mode")
    choice = st.radio("Select a mode:", list(MODES.keys()))

    if st.button("Start Chat"):
        st.session_state.mode = choice
        st.session_state.messages = [
            SystemMessage(content=MODES[choice])
        ]
        st.session_state.model = ChatMistralAI(
            model="mistral-small-2603",
            temperature=0.9,
            max_output_tokens=200,
        )
        st.rerun()

else:
    st.caption(f"Mode: {st.session_state.mode}")

    if st.button("🔄 Change mode / Restart"):
        for key in ["mode", "messages", "model"]:
            st.session_state.pop(key, None)
        st.rerun()

    # Render existing conversation (skip the system message)
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                st.write(msg.content)

    # Chat input
    prompt = st.chat_input("You:")

    if prompt:
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)

        response = st.session_state.model.invoke(st.session_state.messages)
        st.session_state.messages.append(AIMessage(content=response.content))

        with st.chat_message("assistant"):
            st.write(response.content)