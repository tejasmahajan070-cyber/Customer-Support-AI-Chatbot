import streamlit as st

from src.chatbot import chatbot_response, generate_ticket_summary

st.set_page_config(
    page_title="Customer Support AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("Customer Support AI Chatbot")
st.write("AI-powered customer support using RAG")

# Initialize conversation history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
st.sidebar.title("Support Options")

if st.sidebar.button("Reset Conversation"):
    st.session_state.chat_history = []
    st.session_state.messages = []
    st.rerun()

# Ticket summary feature
st.sidebar.subheader("Support Ticket Summary")

customer_issue = st.sidebar.text_area(
    "Enter customer complaint"
)

if st.sidebar.button("Generate Summary"):
    if customer_issue.strip():
        with st.spinner("Generating ticket summary..."):
            summary = generate_ticket_summary(customer_issue)

        st.sidebar.success("Summary Generated")
        st.sidebar.write(summary)
    else:
        st.sidebar.warning("Please enter a complaint.")

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input(
    "Describe your product issue..."
)

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Finding relevant support information..."):
            answer, escalation = chatbot_response(
                user_input,
                st.session_state.chat_history
            )

        st.markdown(answer)

        if escalation:
            st.warning(
                "Escalation required: Human support recommended."
            )

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer
    })

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })