import gradio as gr
import os
import tempfile
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# ------------------ API Setup ------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY in your Hugging Face Space secrets.")

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile"
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = None

# ------------------ Core Logic ------------------
def process_pdfs(files):
    """Reads uploaded PDFs and builds FAISS index."""
    global vector_store
    all_text = ""

    for file in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.read())
            reader = PdfReader(tmp_file.name)
            for page in reader.pages:
                all_text += page.extract_text() or ""

    if not all_text.strip():
        return "⚠️ No readable text found in uploaded files."

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(all_text)

    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return f"✅ {len(files)} file(s) uploaded successfully. {len(chunks)} text chunks indexed!"

def ask_groq(query):
    """Queries the Groq LLM using retrieved context."""
    if vector_store is None:
        return "📂 Please upload at least one PDF first."

    docs = vector_store.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""You are a helpful AI medical assistant.
Use the context below to answer the question concisely and accurately.

Context:
{context}

Question:
{query}

Answer:"""

    try:
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as e:
        return f"⚠️ Groq AI Error: {str(e)}"

# ------------------ Custom CSS ------------------
custom_css = """
body {
  background: linear-gradient(135deg, #FFDEE9 0%, #B5FFFC 100%);
  font-family: 'Poppins', sans-serif;
}
.gradio-container {
  background: rgba(255, 255, 255, 0.8);
  border-radius: 20px;
  box-shadow: 0 0 20px rgba(0,0,0,0.1);
  padding: 20px;
}
button {
  font-weight: 600 !important;
  border-radius: 15px !important;
  transition: all 0.3s ease !important;
}
button:hover {
  transform: scale(1.05);
}
#upload_button {
  background: linear-gradient(45deg, #6A5ACD, #00BFFF) !important;
  color: white !important;
}
#ask_button {
  background: linear-gradient(45deg, #FF69B4, #FF4500) !important;
  color: white !important;
}
textarea, input {
  border-radius: 10px !important;
  border: 2px solid #ddd !important;
}
"""

# ------------------ Gradio Interface ------------------
with gr.Blocks(css=custom_css, title="💊 RAG Medicine Assistant") as app:
    gr.HTML(
        """
        <div style="text-align:center;">
            <h1 style="font-size:2.5em; background:linear-gradient(90deg,#6A5ACD,#FF69B4); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                💊 RAG Medicine Assistant
            </h1>
            <p style="font-size:1.1em; color:#333;">Upload your medicine PDFs and ask any question powered by Groq AI 💬</p>
        </div>
        """
    )

    with gr.Row():
        file_upload = gr.File(label="📂 Upload PDF(s)", file_count="multiple", type="file")
        upload_status = gr.Textbox(label="Status", interactive=False, placeholder="Waiting for file upload...")

    upload_button = gr.Button("🚀 Process Files", elem_id="upload_button")
    upload_button.click(process_pdfs, inputs=file_upload, outputs=upload_status)

    query_input = gr.Textbox(label="💬 Ask your question here", placeholder="e.g., What are the side effects of Paracetamol?")
    answer_output = gr.Textbox(label="Groq AI Response", lines=8, interactive=False, show_copy_button=True)

    ask_button = gr.Button("✨ Ask Groq", elem_id="ask_button")
    ask_button.click(ask_groq, inputs=query_input, outputs=answer_output)

    gr.HTML(
        """
        <div style="text-align:center; margin-top:20px; font-size:0.9em;">
            <p>Built with ❤️ using Groq LLM, FAISS, and Gradio</p>
        </div>
        """
    )

app.launch()
