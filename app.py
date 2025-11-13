import gradio as gr
import os
import tempfile
import pdfplumber
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq

# ------------------ Groq API Setup ------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY in Hugging Face Space secrets.")

client = Groq(api_key=GROQ_API_KEY,)

# ------------------ Global Variables ------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
vector_index = None
chunks = []

# ------------------ Utility Functions ------------------
def extract_text_from_pdfs(files):
    """Extract text from uploaded PDFs."""
    all_texts = []
    for file in files:
        with pdfplumber.open(file.name) as pdf:
            for page in pdf.pages:
                all_texts.append(page.extract_text() or "")
    return "\n".join(all_texts)

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks_list = []
    i = 0
    while i < len(text):
        chunk = text[i:i+chunk_size]
        chunks_list.append(chunk.strip())
        i += chunk_size - overlap
    return chunks_list

def build_faiss_index(chunks_list):
    """Build FAISS index from chunks."""
    embs = embed_model.encode(chunks_list, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    return index, embs

def retrieve_chunks(query, index, chunks_list, top_k=3):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    return [chunks_list[i] for i in I[0]]

# ------------------ Gradio Handlers ------------------
def upload_and_index(files):
    global vector_index, chunks
    if not files:
        return "⚠️ No files uploaded."
    
    text = extract_text_from_pdfs(files)
    if not text.strip():
        return "⚠️ No readable text found in PDFs."
    
    chunks = chunk_text(text)
    vector_index, _ = build_faiss_index(chunks)
    
    return f"✅ {len(files)} PDF(s) uploaded. {len(chunks)} text chunks created and indexed!"

def ask_question(query):
    global vector_index, chunks
    if vector_index is None or not chunks:
        return "⚠️ Please upload and process PDF files first."
    
    try:
        retrieved = retrieve_chunks(query, vector_index, chunks, top_k=4)
        context = "\n\n".join(retrieved)
        
        system = {
            "role": "system",
            "content": "You are a helpful medical assistant. Use only the given context to answer. If info is missing, say 'I don't know.'"
        }
        user_msg = {
            "role": "user",
            "content": f"Question: {query}\n\nContext:\n{context}"
        }
        
        response = client.chat.completions.create(
            messages=[system, user_msg],
            model="llama-3.3-70b-versatile",
            max_output_tokens=700
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Groq AI Error: {e}"

# ------------------ Gen Z–Style UI ------------------
custom_css = """
body {
  background: linear-gradient(135deg, #FFDEE9 0%, #B5FFFC 100%);
  font-family: 'Poppins', sans-serif;
}
.gradio-container {
  background: rgba(255, 255, 255, 0.85);
  border-radius: 20px;
  box-shadow: 0 0 20px rgba(0,0,0,0.1);
  padding: 20px;
}
button {
  font-weight: 600 !important;
  border-radius: 15px !important;
  transition: all 0.3s ease !important;
}
button:hover { transform: scale(1.05); }
#upload_button { background: linear-gradient(45deg, #6A5ACD, #00BFFF) !important; color: white !important; }
#ask_button { background: linear-gradient(45deg, #FF69B4, #FF4500) !important; color: white !important; }
textarea, input { border-radius: 10px !important; border: 2px solid #ddd !important; }
"""

with gr.Blocks(css=custom_css, title="💊 RAG Medicine Assistant") as app:
    gr.HTML(
        "<h1 style='text-align:center; font-size:2.5em; background:linear-gradient(90deg,#6A5ACD,#FF69B4); -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>💊 RAG Medicine Assistant</h1>"
    )
    gr.Markdown("<p style='text-align:center;'>Upload medicine PDFs and ask questions powered by Groq AI 💬</p>")

    with gr.Row():
        file_upload = gr.File(label="📂 Upload PDF(s)", file_count="multiple", type="file")
        upload_status = gr.Textbox(label="Status", interactive=False)

    upload_button = gr.Button("🚀 Process Files", elem_id="upload_button")
    upload_button.click(upload_and_index, inputs=file_upload, outputs=upload_status)

    query_input = gr.Textbox(label="💬 Ask your question", placeholder="e.g., What are the side effects of Paracetamol?")
    answer_output = gr.Textbox(label="Groq AI Response", lines=8, interactive=False, show_copy_button=True)

    ask_button = gr.Button("✨ Ask Groq", elem_id="ask_button")
    ask_button.click(ask_question, inputs=query_input, outputs=answer_output)

    gr.HTML("<div style='text-align:center; margin-top:20px; font-size:0.9em;'>Built with ❤️ using Groq LLM, FAISS, and Gradio</div>")

app.launch()
