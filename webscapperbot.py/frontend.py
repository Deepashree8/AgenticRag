import streamlit as st
import requests

st.set_page_config(page_title="Gemini CoT Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Gemini CoT Chatbot")
st.write("Ask me anything, I will reason step-by-step.")

# Chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

user_input = st.chat_input("Type your question here...")

if user_input:
    # Call FastAPI backend
    response = requests.post(
        "http://127.0.0.1:8000/chat",
        json={"user_input": user_input}
    )
    bot_reply = response.json().get("response", "")

    # Store messages
    st.session_state["messages"].append(("You", user_input))
    st.session_state["messages"].append(("Bot", bot_reply))

# Display chat
for sender, msg in st.session_state["messages"]:
    with st.chat_message("user" if sender == "You" else "assistant"):
        st.markdown(msg)
#####################################################
files = st.file_uploader(
    "Upload multiple files",
    type=["csv", "png", "jpg", "jpeg", "pdf"],
    accept_multiple_files=True
)

if files:
    st.write(f"Received {len(files)} file(s):")
    for f in files:
        st.write("-", f.name, f"({f.type}, {f.size} bytes)")
        
##################################################  
st.title("Webpage QA")

url = st.text_input("Enter webpage URL")
question = st.text_input("Enter your question")

if st.button("Submit"):
    if url and question:
        with st.spinner("Fetching content and searching..."):
            try:
                # Send request to FastAPI backend
                response = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={"url": url, "question": question}
                )
                data = response.json()

                if "error" in data:
                    st.error(f"Error: {data['error']}")
                else:
                    st.subheader("Answer")
                    st.write(data["answer"])

                    # Optionally show snippet
                    with st.expander("Show snippet of webpage content used"):
                        st.text(data["used_content"])

                    # Show PDF link
                    st.success(f"Full content saved as PDF: {data['pdf_path']}")

            except Exception as e:
                st.error(f"Request failed: {e}")
    else:
        st.warning("Please provide both a URL and a question.")