import streamlit as st
import requests



st.set_page_config(page_title="Stateless RAG QA", layout="wide")
st.title("📄 Stateless RAG QA (LangGraph + Gemini + Qdrant)")

# --- URL Upload ---
url_input = st.text_input("Enter URL to ingest")
if st.button("Ingest URL"):
    if url_input:
        try:
            resp = requests.post(f"{BACKEND_URL}/ingest", json={"url": url_input})
            if resp.status_code == 200:
                st.success(resp.json()["status"])
            else:
                st.error(resp.text)
        except Exception as e:
            st.error(str(e))

# --- Ask Question ---
question_input = st.text_input("Ask a question about ingested content")
if st.button("Ask"):
    if question_input:
        try:
            resp = requests.post(f"{BACKEND_URL}/chat", json={"message": question_input})
            if resp.status_code == 200:
                answer = resp.json()["answer"]
                st.markdown(f"**Answer:** {answer}")
            else:
                st.error(resp.text)
        except Exception as e:
            st.error(str(e))
