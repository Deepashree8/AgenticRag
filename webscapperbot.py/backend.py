from fastapi import FastAPI
from pydantic import BaseModel
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
import requests
from bs4 import BeautifulSoup
from transformers import pipeline
from transformers import AutoTokenizer
from fpdf import FPDF

import os
os.environ["GOOGLE_API_KEY"] = "###########"


# -----------------------------
# State Definition
# -----------------------------
class MessageState(TypedDict):
    messages: list[str]

class ChatRequest(BaseModel):
    user_input: str

# -----------------------------
# Gemini Model
# -----------------------------
model = init_chat_model("gemini-2.5-flash-lite", model_provider="google_genai")

# -----------------------------
# Prompt Builder
# -----------------------------
def build_cot_prompt(history: list[str]) -> str:
    question = history[-1]
    return f"""You are a step-by-step reasoning assistant. 
Always show numbered reasoning steps before the final answer.

Format:
Step 1: ...
Step 2: ...
...
Final Answer: <answer>

Question: {question}
"""

# -----------------------------
# Graph Nodes
# -----------------------------
def chatbot(state: MessageState) -> MessageState:
    prompt = build_cot_prompt(state["messages"])
    response = model.invoke(prompt)
    return {"messages": state["messages"] + [response.content]}

graph_builder_chat = StateGraph(MessageState)
graph_builder_chat.add_node("chatbot", chatbot)
graph_builder_chat.add_edge(START, "chatbot")
graph_builder_chat.add_edge("chatbot", END)
graph_base_chat = graph_builder_chat.compile()

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI()

@app.post("/chat")
async def chat(request: ChatRequest):
    result = graph_base_chat.invoke(MessageState(messages=[request.user_input]))
    return {"response": result["messages"][-1]}




 #Load Hugging Face QnA model once at startup
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

class QARequest(BaseModel):
    url: str
    question: str
    
def save_as_pdf(text, filename="webpage_content.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=12)

    for line in text.split("\n"):
        if line.strip():  # skip empty lines
            pdf.multi_cell(0, 10, line)

    file_path = os.path.join(os.getcwd(), filename)
    pdf.output(file_path)
    
    print(f"✅ PDF saved at: {file_path}")
    return file_path



@app.post("/ask")
def ask_question(data: QARequest):
    try:
        # Fetch webpage
        response = requests.get(
            data.url,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        soup = BeautifulSoup(response.content, "html.parser")
        paragraphs = [p.get_text(strip=True) for p in soup.find_all(["p", "h1", "h2", "h3"])]
        content = "\n".join(paragraphs)

        if not content.strip():
            return {"error": "No readable content extracted from this URL."}

        # Save full content as PDF (separate from questions)
        pdf_path = save_as_pdf(content)

        # Handle question separately (search snippet)
        question_lower = data.question.lower()
        content_lower = content.lower()

        if question_lower in content_lower:
            idx = content_lower.index(question_lower)
            snippet = content[max(0, idx-100): idx+200]
            answer = f"Found something relevant:\n...{snippet}..."
        else:
            answer = "No exact match found. Here is a snippet from the page:\n" + content[:500]

        return {
            "url": data.url,
            "question": data.question,
            "answer": answer,
            "pdf_path": pdf_path,
            "used_content": content[:500]  # snippet for preview
        }

    except Exception as e:
        return {"error": str(e)}