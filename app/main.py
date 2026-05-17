import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="Mental Health Support Chat",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Mental Health Support Chat")
st.markdown("*A safe space to talk. Powered by emotion-aware AI.*")
st.divider()

# Initialize chatbot once and cache it
@st.cache_resource
def load_chatbot():
    from app.chatbot import EmotionAwareChatbot
    return EmotionAwareChatbot()

bot = load_chatbot()

# Initialize chat history in session
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.emotions = []

# Display chat history
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and i // 2 < len(st.session_state.emotions):
            emotion = st.session_state.emotions[i // 2]
            st.caption(f"Detected emotion: {emotion['emoji']} {emotion['top_emotion']} ({int(emotion['confidence']*100)}% confidence)")

# Chat input
if user_input := st.chat_input("How are you feeling today?"):

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = bot.respond(user_input)

        st.markdown(result["response"])
        emotion = result["emotion"]
        st.caption(f"Detected emotion: {emotion['emoji']} {emotion['top_emotion']} ({int(emotion['confidence']*100)}% confidence)")

        with st.expander("📚 Knowledge used"):
            for k in result["knowledge_used"]:
                st.markdown(f"- {k}")

    st.session_state.messages.append({"role": "assistant", "content": result["response"]})
    st.session_state.emotions.append(result["emotion"])

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This chatbot uses:
    - **DistilRoBERTa** for emotion classification
    - **FAISS + MiniLM** for knowledge retrieval  
    - **Claude** for empathetic response generation
    """)
    st.divider()
    if st.button("🔄 Reset Conversation"):
        st.session_state.messages = []
        st.session_state.emotions = []
        bot.reset()
        st.rerun()
    st.divider()
    st.warning("⚠️ This is not a substitute for professional mental health care.")