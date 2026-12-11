import streamlit as st
from dotenv import load_dotenv

from crew import run_customer_support_crew, stream_customer_support_crew

load_dotenv()

st.set_page_config(
    page_title="CrewAI Customer Support Agent",
    page_icon="🎧",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! How may I assist you today? Ask a support question or say hello, "
                "and I'll give you a single clear, verified response."
            ),
        }
    ]

with st.sidebar:
    st.title("🎧 Support Agent Settings")
    st.caption("Sequential Crew • `verbose=True` • `memory=True`")
    st.divider()

    enable_streaming = st.toggle("Enable Streaming Response", value=True)
    st.caption("Stream tokens progressively in the chat or display once complete.")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chat cleared! How may I assist you today?",
            }
        ]
        st.rerun()

st.title("🎧 CrewAI Customer Support Assistant")
st.markdown(
    "Sequential pipeline: **Agent 1 (RAG `@tool`)** → **Agent 2 (`SerperDevTool`)** → "
    "**Agent 3 (Best Response Selector & Google Sheets Logger)**"
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Say hi or ask a customer support question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Running Agent 1 → Agent 2 → Agent 3...", expanded=False)

        if enable_streaming:
            response_text = st.write_stream(stream_customer_support_crew(prompt))
        else:
            response_text = run_customer_support_crew(prompt)
            st.markdown(response_text)

        status_box.update(label="Response ready!", state="complete", expanded=False)

    st.session_state.messages.append({"role": "assistant", "content": response_text})
    