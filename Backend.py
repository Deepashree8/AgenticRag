import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_community.vectorstores import Qdrant as QdrantVectorStore

from qdrant_client import QdrantClient
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

import os
QDRANT_URL="###########"
COLLECTION_NAME="demo_collections"
# ---------------- Config ----------------
GEMINI_API_KEY = "#######"



if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set in .env")

# ---------------- LLM & Embeddings ----------------
response_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=GEMINI_API_KEY)
grader_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=GEMINI_API_KEY, temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url="########################",
    api_key="##################"
)
qdrant_client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config={
        "size": 768,
        "distance": "Cosine"
    }
)

# ---------------- Prompts ----------------
GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)

REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:\n ------- \n{question}\n ------- \n"
    "Formulate an improved question:"
)

GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n"
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no'."
)

# ---------------- Helpers ----------------
def fetch_text(url: str) -> str:
    r = requests.get(url, timeout=15, headers={"User-Agent": "agentic-rag"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for s in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        s.decompose()
    return "\n\n".join(tag.get_text(" ", strip=True) for tag in soup.find_all(["p","h1","h2","h3","li"]))

def chunk_text(content: str, size=800, overlap=100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return [Document(page_content=t) for t in splitter.split_text(content)]

# ---------------- Tools ----------------
def retriever_tool(query: str, k: int = 4) -> str:
    """Retrieve relevant chunks from the Qdrant vector store given a query."""
    vectordb = QdrantVectorStore(client=qdrant_client, collection_name=COLLECTION_NAME, embedding=embeddings)
    docs = vectordb.similarity_search(query, k=k)
    return "\n\n".join(d.page_content for d in docs)

retriever_node = ToolNode([retriever_tool])

# ---------------- LangGraph nodes ----------------
def generate_answer(state):
    question = state["messages"][0]["content"]
    context = state["messages"][-1]["content"]
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}

def rewrite_question(state):
    question = state["messages"][0]["content"]
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [{"role": "user", "content": response.content}]}

def grade_documents(state) -> Literal["generate_answer", "rewrite_question"]:
    question = state["messages"][0]["content"]
    context = state["messages"][-1]["content"]
    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = grader_model.invoke([{"role": "user", "content": prompt}])
    score = response.content.strip().lower()
    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"

def generate_query_or_respond(state):
    response = response_model.bind_tools([retriever_tool]).invoke(state["messages"])
    return {"messages": [response]}

# ---------------- Build workflow ----------------
workflow = StateGraph(list)

workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", retriever_node)
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)

workflow.add_edge("START", "generate_query_or_respond")
workflow.add_conditional_edges("generate_query_or_respond", tools_condition, {"tools":"retrieve", "END":"END"})
workflow.add_conditional_edges("retrieve", grade_documents)
workflow.add_edge("generate_answer", "END")
workflow.add_edge("rewrite_question", "generate_query_or_respond")

graph = workflow.compile()

# ---------------- FastAPI ----------------
app = FastAPI(title="Agentic RAG LangGraph Backend")

class ChatRequest(BaseModel):
    message: str

class IngestRequest(BaseModel):
    url: str

@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        text = fetch_text(req.url)
        docs = chunk_text(text)
        QdrantVectorStore.from_documents(docs, embedding=embeddings, client=qdrant_client, collection_name=COLLECTION_NAME)
        return {"status": f"Ingested {len(docs)} chunks from {req.url}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        messages_state = {"messages": [{"role":"user","content": req.message}]}
        output_state = graph.run(messages_state)
        return {"answer": output_state["messages"][-1]["content"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
