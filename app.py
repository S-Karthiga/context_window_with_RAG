
import streamlit as st
import os
import hashlib
import numpy as np
import faiss

from io import BytesIO
from docx import Document
from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="AURIX AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. AURIX AI - PROFESSIONAL UI DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101C1B;
    --sidebar: #142320;
    --card: #1B2B28;
    --card2: #223630;
    --green: #65D6B0;
    --gold: #D9B978;
    --white: #F4F7F4;
    --muted: #B8C9C2;
}

/* MAIN BACKGROUND */

.stApp {
    background: var(--bg);
    color: var(--white);
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HEADER */

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid #345047;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] * {
    color: var(--white);
}

/* BRAND */

.brand-title {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: 1px;
    color: var(--white);
}

.brand-accent {
    color: var(--green);
}

.brand-caption {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 2px;
}

/* MAIN HEADING */

.hero-title {
    color: var(--white);
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-bottom: 5px;
}

.hero-subtitle {
    color: var(--muted);
    font-size: 14px;
    letter-spacing: 1.5px;
    margin-bottom: 28px;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: var(--white) !important;
    font-weight: 700 !important;
}

/* GENERAL TEXT */

p, li, label {
    color: var(--white);
}

/* DASHBOARD CARDS */

.info-card {
    background: linear-gradient(
        135deg,
        #1B2B28,
        #223630
    );

    border: 1px solid #426257;
    border-radius: 16px;
    padding: 22px;
    min-height: 110px;
    transition: 0.3s ease;
}

.info-card:hover {
    border-color: var(--green);
    transform: translateY(-2px);
}

.info-card h4 {
    color: var(--muted) !important;
    font-size: 13px;
    font-weight: 500;
    margin: 0;
}

.info-card p {
    color: var(--green);
    font-size: 28px;
    font-weight: 800;
    margin-top: 10px;
}

/* CHAT MESSAGES */

.stChatMessage {
    background: #1B2B28;
    border: 1px solid #426257;
    border-radius: 15px;
    padding: 16px;
    margin-bottom: 12px;
}

/* CHAT INPUT */

.stChatInput textarea {
    background: #223630 !important;
    color: #FFFFFF !important;
    border: 1px solid #65D6B0 !important;
    border-radius: 12px !important;
}

.stChatInput textarea::placeholder {
    color: #B8C9C2 !important;
}

/* BUTTONS */

.stButton > button {
    background: #65D6B0;
    color: #10201B !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: #D9B978;
    color: #10201B !important;
    border: none;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #1B2B28;
    border: 1px dashed #65D6B0;
    border-radius: 14px;
    padding: 12px;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* DIVIDER */

hr {
    border-color: #345047;
}

/* FOOTER */

.footer {
    color: #B8C9C2;
    font-size: 12px;
    text-align: center;
    padding-top: 30px;
}

/* LINKS */

a {
    color: #65D6B0 !important;
}

/* SELECT BOX */

div[data-baseweb="select"] > div {
    background-color: #223630;
    border-color: #426257;
    color: white;
}

/* TEXT INPUTS */

.stTextInput input,
.stTextArea textarea {
    background: #223630 !important;
    color: white !important;
    border: 1px solid #426257 !important;
}

/* CHECKBOX */

.stCheckbox label {
    color: #F4F7F4 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero-title">
    AURIX <span class="brand-accent">AI</span>
</div>

<div class="hero-subtitle">
    INTELLIGENT DOCUMENT ASSISTANT
    &nbsp; • &nbsp; POWERED BY RAG
</div>
""", unsafe_allow_html=True)


# ==========================================
# 4. GROQ API CONNECTION
# ==========================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error(
        "GROQ_API_KEY not found. "
        "Please add your API key to the .env file."
    )
    st.stop()

client = Groq(api_key=api_key)


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


with st.spinner("Loading AURIX AI model..."):

    embedding_model = load_embedding_model()


# ==========================================
# 6. DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_text(filename, file_bytes):

    filename = filename.lower()

    # PDF extraction

    if filename.endswith(".pdf"):

        reader = PdfReader(
            BytesIO(file_bytes)
        )

        text = ""

        for page in reader.pages:

            text += (
                page.extract_text() or ""
            ) + "\n"

        return text

    # DOCX extraction

    elif filename.endswith(".docx"):

        doc = Document(
            BytesIO(file_bytes)
        )

        return "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

    # TXT extraction

    elif filename.endswith(".txt"):

        return file_bytes.decode(
            "utf-8",
            errors="ignore"
        )

    return ""


# ==========================================
# 7. DOCUMENT CHUNKING AND FAISS DATABASE
# ==========================================

@st.cache_resource
def build_vector_database(files_data):

    documents = []

    # Extract text from uploaded documents

    for filename, file_bytes in files_data:

        text = extract_text(
            filename,
            file_bytes
        )

        if text.strip():

            documents.append({
                "filename": filename,
                "text": text
            })

    if not documents:

        raise ValueError(
            "No readable text found in uploaded documents."
        )

    # Text chunking

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = []

    for doc in documents:

        doc_chunks = splitter.split_text(
            doc["text"]
        )

        for chunk in doc_chunks:

            chunks.append({
                "filename": doc["filename"],
                "text": chunk
            })

    if not chunks:

        raise ValueError(
            "Document chunking failed."
        )

    # Generate embeddings

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=False
    )

    embedding_array = np.array(
        embeddings
    ).astype("float32")

    # Create FAISS index

    dimension = embedding_array.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embedding_array)

    return index, chunks, len(documents)


# ==========================================
# 8. DOCUMENT RETRIEVAL
# ==========================================

def retrieve_documents(
    query,
    index,
    chunks
):

    query_embedding = embedding_model.encode(
        [query]
    )

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        min(3, index.ntotal)
    )

    results = []

    for idx in indices[0]:

        if idx != -1:

            results.append(
                chunks[idx]
            )

    return results


# ==========================================
# 9. AURIX AI RAG CHATBOT
# ==========================================

def rag_chatbot(
    query,
    index,
    chunks
):

    # Retrieve relevant documents

    results = retrieve_documents(
        query,
        index,
        chunks
    )

    # Build context

    context = "\n\n".join(
        [
            f"Source: {doc['filename']}\n{doc['text']}"
            for doc in results
        ]
    )

    # Groq LLM response

    response = client.chat.completions.create(

        model="openai/gpt-oss-120b",

        messages=[

            {
                "role": "system",

                "content": """
                You are AURIX AI, an intelligent
                document assistant.

                Answer the user's question using
                only the provided document context.

                Give clear, accurate and well-structured
                answers.

                If the answer is not available in the
                uploaded documents, clearly say that
                the information was not found.

                Do not invent information.
                """
            },

            {
                "role": "user",

                "content": f"""
                DOCUMENT CONTEXT:

                {context}

                USER QUESTION:

                {query}

                Answer based on the document context.
                """
            }

        ],

        temperature=0.2
    )

    answer = response.choices[0].message.content

    # Identify source documents

    sources = list(
        dict.fromkeys(
            doc["filename"]
            for doc in results
        )
    )

    return answer, sources


# ==========================================
# 10. SESSION STATE INITIALIZATION
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


if "document_signature" not in st.session_state:

    st.session_state.document_signature = None


# ==========================================
# 11. SIDEBAR DESIGN
# ==========================================

with st.sidebar:

    st.markdown("""
    <div class="brand-title">
        ✦ AURIX <span class="brand-accent">AI</span>
    </div>

    <div class="brand-caption">
        DOCUMENT INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 📂 Document Library")

    st.caption(
        "Upload your documents to begin."
    )

    uploaded_files = st.file_uploader(

        "Choose your documents",

        type=[
            "pdf",
            "docx",
            "txt"
        ],

        accept_multiple_files=True,

        help="Supported formats: PDF, DOCX and TXT"

    )

    st.divider()

    st.markdown("### ⚙️ System Information")

    st.markdown("""
    **AI Model:** Groq

    **Embedding Model:** MiniLM

    **Vector Database:** FAISS

    **Architecture:** RAG
    """)

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.markdown("""
    <div class="footer">
        AURIX AI<br>
        Intelligent Document Assistant
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 12. DOCUMENT PROCESSING
# ==========================================

if uploaded_files:

    files_data = tuple(
        sorted(
            [
                (
                    file.name,
                    file.getvalue()
                )
                for file in uploaded_files
            ],
            key=lambda x: x[0]
        )
    )

    # Document signature

    signature = hashlib.sha256(
        b"".join(
            filename.encode("utf-8") + file_bytes
            for filename, file_bytes in files_data
        )
    ).hexdigest()

    # Reset chat if documents change

    if (
        st.session_state.document_signature
        != signature
    ):

        st.session_state.document_signature = signature

        st.session_state.messages = []

    try:

        with st.spinner(
            "AURIX AI is processing your documents..."
        ):

            index, chunks, total_documents = (
                build_vector_database(files_data)
            )

        st.success(
            "Your documents are successfully processed!"
        )

        # ==========================================
        # 13. DASHBOARD
        # ==========================================

        st.markdown("### Your Workspace")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(f"""
            <div class="info-card">
                <h4>DOCUMENTS UPLOADED</h4>
                <p>{total_documents}</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown(f"""
            <div class="info-card">
                <h4>TEXT CHUNKS</h4>
                <p>{len(chunks)}</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:

            st.markdown("""
            <div class="info-card">
                <h4>AI STATUS</h4>
                <p>● Online</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ==========================================
        # 14. CHAT INTERFACE
        # ==========================================

        st.markdown(
            "### 💬 Chat with your Documents"
        )

        st.caption(
            "Ask questions and get intelligent answers "
            "from your uploaded files."
        )

        # Display previous messages

        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):

                st.markdown(
                    message["content"]
                )

                if (
                    message["role"] == "assistant"
                    and message.get("sources")
                ):

                    st.caption(
                        "📄 Sources: "
                        + ", ".join(
                            message["sources"]
                        )
                    )

        # Chat input

        question = st.chat_input(
            "Ask anything about your documents..."
        )

        if question:

            # Display user message

            st.session_state.messages.append({

                "role": "user",

                "content": question

            })

            with st.chat_message("user"):

                st.markdown(question)

            # Generate AI response

            with st.chat_message("assistant"):

                with st.spinner(
                    "AURIX AI is thinking..."
                ):

                    try:

                        answer, sources = rag_chatbot(
                            question,
                            index,
                            chunks
                        )

                        st.markdown(answer)

                        st.caption(
                            "📄 Sources: "
                            + ", ".join(sources)
                        )

                        st.session_state.messages.append({

                            "role": "assistant",

                            "content": answer,

                            "sources": sources

                        })

                    except Exception as e:

                        st.error(
                            f"Unable to generate answer: {e}"
                        )

        # ==========================================
        # 15. FOOTER
        # ==========================================

        st.markdown("""
        <div class="footer">
            AURIX AI · Built with RAG, FAISS & Groq
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:

        st.error(
            f"Document processing error: {e}"
        )


# ==========================================
# 16. WELCOME SCREEN
# ==========================================

else:

    st.markdown("""
    <div style="
        background: linear-gradient(
            135deg,
            #1B2B28,
            #223630
        );
        border: 1px solid #426257;
        border-radius: 20px;
        padding: 38px;
        margin-top: 25px;
    ">

        <div style="
            font-size: 42px;
            color: #65D6B0;
        ">
            ✦
        </div>

        <h2 style="
            color: #F4F7F4;
            font-size: 30px;
        ">
            Welcome to AURIX AI
        </h2>

        <p style="
            color: #B8C9C2;
            font-size: 16px;
        ">
            Your documents. Your questions.
            Intelligent answers.
        </p>

        <p style="
            color: #F4F7F4;
            font-size: 14px;
            line-height: 1.8;
        ">
            Upload your PDF, Word or text files using
            the document library in the sidebar.
            AURIX AI will process your documents and
            allow you to interact with them.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ✨ What You Can Do")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        **📄 Upload Documents**

        Upload PDF, DOCX and TXT files.
        """)

    with col2:

        st.markdown("""
        **🔍 Smart Retrieval**

        Retrieve relevant information using AI embeddings.
        """)

    with col3:

        st.markdown("""
        **💬 Ask Questions**

        Get document-based answers powered by Groq.
        """)

    st.markdown("""
    <div class="footer">
        AURIX AI · Intelligent Document Assistant
    </div>
    """, unsafe_allow_html=True)
