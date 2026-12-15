
import streamlit as st

st.set_page_config(
    page_title="AURIX AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp {
    background-color: #111827;
    color: white;
}

.stMarkdown p, .stMarkdown li {
    color: white !important;
}

h1, h2, h3 {
    color: #60A5FA !important;
}

[data-testid="stChatMessage"] {
    background-color: #17243A;
    color: white;
    border-radius: 12px;
}

.stMarkdown a {
    color: #38BDF8 !important;
}

/* Sidebar Background */
[data-testid="stSidebar"] {
    background-color: #1E293B !important;
}

/* Chat Message Background */
[data-testid="stChatMessage"] {
    background-color: #263449 !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    padding: 15px !important;
}

/* Chat Input */
[data-testid="stChatInput"] {
    background-color: #263449 !important;
    border-radius: 12px !important;
}

/* ===== BUTTON STYLING ===== */

.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
    transition: 0.3s ease;
}

/* Button Hover */
.stButton > button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
    border: 1px solid #60A5FA !important;
}

/* Chat Send Button */
[data-testid="stChatInput"] button {
    background-color: #2563EB !important;
    color: white !important;
}
/* ===== CHAT INPUT STYLING ===== */

[data-testid="stChatInput"] textarea {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    border: 1px solid #60A5FA !important;
    border-radius: 12px !important;
    caret-color: #FFFFFF !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #CBD5E1 !important;
}

/* Input Focus */
[data-testid="stChatInput"]:focus-within {
    border-color: #38BDF8 !important;
}

/* Selection */
::selection {
    background-color: #2563EB;
    color: white;
}
</style>
""", unsafe_allow_html=True)

import os
import hashlib
import numpy as np
import faiss
import sqlite3
import uuid
from tavily import TavilyClient

from io import BytesIO
from docx import Document
from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from datetime import datetime

# CHAT HISTORY DATABASE

def init_chat_database():
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            chat_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT,
            role TEXT,
            content TEXT,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()


init_chat_database()

def create_new_chat(title="New Chat"):
    chat_id = str(uuid.uuid4())

    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO chats VALUES (?, ?, ?)",
        (
            chat_id,
            title,
            datetime.now().strftime("%d-%m-%Y %I:%M %p")
        )
    )

    conn.commit()
    conn.close()

    return chat_id


def update_chat_title(chat_id, title):
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE chats SET title = ? WHERE chat_id = ?",
        (title, chat_id)
    )

    conn.commit()
    conn.close()


def save_chat_message(chat_id, role, content, timestamp):
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        """INSERT INTO messages
        (chat_id, role, content, timestamp)
        VALUES (?, ?, ?, ?)""",
        (chat_id, role, content, timestamp)
    )

    conn.commit()
    conn.close()


def load_chat_messages(chat_id):
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT role, content, timestamp FROM messages WHERE chat_id = ?",
        (chat_id,)
    )

    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "role": row[0],
            "content": row[1],
            "timestamp": row[2]
        }
        for row in rows
    ]


def get_chat_history():
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT chat_id, title, created_at FROM chats ORDER BY rowid DESC"
    )

    chats = cursor.fetchall()
    conn.close()

    return chats


def delete_chat(chat_id):
    conn = sqlite3.connect("aurix_chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM messages WHERE chat_id = ?", (chat_id,)
    )

    cursor.execute(
        "DELETE FROM chats WHERE chat_id = ?", (chat_id,)
    )

    conn.commit()
    conn.close()

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

load_dotenv()


# ==========================================
# 2. AURIX AI - PROFESSIONAL UI DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    font-family: 'Inter', sans-serif;
}

.stApp p, .stApp span, .stApp label, .stApp li,
.stMarkdown, .stMarkdown p {
    color: #111111 !important;
}

h1, h2, h3, h4 {
    color: #000000 !important;
}

section[data-testid="stSidebar"] {
    background-color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] * {
    color: #000000 !important;
}

[data-testid="stChatMessage"] {
    background-color: #F1F5F9 !important;
    border: 1px solid #CBD5E1 !important;
    color: #000000 !important;
}

.stTextInput input,
.stTextArea textarea,
[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 2px solid #64748B !important;
}

.stButton button {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}

a {
    color: #0000CC !important;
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

# TAVILY WEB SEARCH CONNECTION

tavily_api_key = os.getenv("TAVILY_API_KEY")

if not tavily_api_key:
    st.error("TAVILY_API_KEY not found in .env file.")
    st.stop()

tavily_client = TavilyClient(
    api_key=tavily_api_key
)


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
# WEB SEARCH FUNCTION
# ==========================================

def web_search(query):

    response = tavily_client.search(
        query=str(query).strip(),
        max_results=5
    )

    search_results = []

    for result in response.get("results", []):

        search_results.append({
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "content": result.get("content", "")
        })

    return search_results


def search_images(query):
    images = []

    # Primary: Tavily Image Search
    try:
        response = tavily_client.search(
            query=str(query).strip(),
            max_results=8,
            include_images=True
        )

        images = response.get("images", [])

    except Exception as e:
        print("Tavily image search failed:", e)

    # Fallback: Wikimedia Commons
    if not images:
        try:
            import requests

            url = "https://commons.wikimedia.org/w/api.php"

            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 600,
                "format": "json"
            }

            response = requests.get(
                url, params=params, timeout=15
            )

            data = response.json()

            pages = data.get("query", {}).get("pages", {})

            for page in pages.values():
                info = page.get("imageinfo", [])

                if info:
                    images.append(
                        info[0].get("thumburl")
                        or info[0].get("url")
                    )

        except Exception as e:
            print("Fallback image search failed:", e)

    return images


# ==========================================
# WEB AI CHATBOT
# ==========================================

def web_chatbot(query):

    results = web_search(query)

    if not results:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are AURIX AI, a helpful general AI assistant.
                    Answer general knowledge questions clearly.
                    Use simple language.
                    If you are uncertain, mention it.
                    """
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content, []

    context = ""

    for i, result in enumerate(results, 1):
        context += f"""
Source {i}
Title: {result['title']}
URL: {result['url']}
Content: {result['content']}
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": """
You are AURIX AI, an intelligent research assistant.
Answer using the provided internet search results.
Do not invent facts.
Use simple language.
Mention dates when relevant.
"""
            },
            {
                "role": "user",
                "content": f"""
Question: {query}

Search Results:
{context}
"""
            }
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    sources = [
        {"title": r["title"], "url": r["url"]}
        for r in results
    ]

    return answer, sources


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

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = create_new_chat()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_signature" not in st.session_state:
    st.session_state.document_signature = None


# ==========================================
# 11. SIDEBAR DESIGN
# ==========================================

with st.sidebar:

    st.divider()

    st.markdown("### 💬 Chat Management")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("### 💬 Chat History")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.active_chat_id = create_new_chat()
        st.session_state.messages = []
        st.rerun()

    chat_history = get_chat_history()

    if chat_history:
        chat_options = {
            f"{chat[1]} - {chat[2]}": chat[0]
            for chat in chat_history
        }

        selected_chat = st.selectbox(
            "Previous Chats",
            list(chat_options.keys())
        )

        if st.button("📂 Open Chat", use_container_width=True):
            chat_id = chat_options[selected_chat]
            st.session_state.active_chat_id = chat_id
            st.session_state.messages = load_chat_messages(chat_id)
            st.rerun()

        if st.button("🗑️ Delete Chat", use_container_width=True):
            chat_id = chat_options[selected_chat]
            delete_chat(chat_id)

            if st.session_state.active_chat_id == chat_id:
                st.session_state.active_chat_id = create_new_chat()
                st.session_state.messages = []

            st.rerun()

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

            index, chunks, total_documents = build_vector_database(
                files_data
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

            user_timestamp = datetime.now().strftime("%d-%m-%Y %I:%M %p")

            st.session_state.messages.append({
                "role": "user",
                "content": question,
                "timestamp": user_timestamp
            })
            if len(st.session_state.messages) == 1:
                update_chat_title(
                    st.session_state.active_chat_id,
                    question[:35]
                )

            save_chat_message(
                st.session_state.active_chat_id,
                "user",
                question,
                user_timestamp
            )

            with st.chat_message("user"):

                st.markdown(question)

            # Generate AI response

            with st.chat_message("assistant"):

                with st.spinner(
                    "AURIX AI is thinking..."
                ):

                    try:

                        image_keywords = [
                            "image", "images", "picture", "pictures",
                            "photo", "photos", "show me", "display",
                            "give me"
                        ]

                        is_image_request = any(
                            word in question.lower()
                            for word in image_keywords
                        )

                        if is_image_request:
                            answer = "Here are the images you requested."
                            sources = []
                        else:
                            answer, sources = rag_chatbot(
                                question,
                                index,
                                chunks
                            )

                        st.markdown(answer)

                        # IMAGE SEARCH AND DISPLAY

                        if is_image_request:

                            image_results = search_images(question)

                            image_urls = []

                            for img in image_results:
                                if isinstance(img, str):
                                    image_urls.append(img)
                                elif isinstance(img, dict):
                                    url = img.get("url") or img.get("image_url")
                                    if url:
                                        image_urls.append(url)

                            if image_urls:
                                st.markdown("### 🖼️ Related Images")
                                st.image(image_urls[:6], use_container_width=True)
                            else:
                                st.info("No images found. Please try another search.")

                        st.caption(
                            "📄 Sources: "
                            + ", ".join(sources)
                        )

                        assistant_timestamp = datetime.now().strftime("%d-%m-%Y %I:%M %p")

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "timestamp": assistant_timestamp,
                            "sources": sources
                        })

                        save_chat_message(
                            st.session_state.active_chat_id,
                            "assistant",
                            answer,
                            assistant_timestamp
                        )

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
    # ==========================================
    # GENERAL AI CHAT
    # ==========================================

    st.markdown("### 💬 Chat with AURIX AI")

    st.caption(
        "Ask general questions and get answers "
        "using real-time internet search."
    )

    # Display chat history

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])
            st.caption(
    "🕒 " + message.get("timestamp", "No timestamp")
)

            if message.get("timestamp"):
                st.caption("🕒 " + message["timestamp"])

            if message.get("sources"):

                st.markdown("**🔗 References:**")

                for source in message["sources"]:

                    st.markdown(
                        f"- [{source['title']}]({source['url']})"
                    )

    # General question input

    question = st.chat_input(
        "Ask anything..."
    )

    if question:

        user_timestamp = datetime.now().strftime("%d-%m-%Y %I:%M %p")

        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "timestamp": user_timestamp
        })

        save_chat_message(
            st.session_state.active_chat_id,
            "user",
            question,
            user_timestamp
        )

        if len(st.session_state.messages) == 1:
            update_chat_title(
                st.session_state.active_chat_id,
                question[:35]
            )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("AURIX AI is researching..."):

                try:
                    image_keywords = [
                        "image", "images", "picture", "pictures",
                        "photo", "photos", "show me", "display",
                        "give me"
                    ]

                    is_image_request = any(
                        word in question.lower()
                        for word in image_keywords
                    )

                    if is_image_request:

                        image_results = search_images(question)

                        image_urls = []

                        for img in image_results:
                            if isinstance(img, str):
                                image_urls.append(img)
                            elif isinstance(img, dict):
                                url = img.get("url") or img.get("image_url")
                                if url:
                                    image_urls.append(url)

                        answer = "Here are the images you requested."
                        sources = []

                        st.markdown(answer)

                        if image_urls:
                            st.markdown("### 🖼️ Related Images")
                            st.image(image_urls[:6], use_container_width=True)
                        else:
                            st.info("No images found. Please try another search.")

                    else:
                        greetings = ["hi", "hello", "hey", "bye", "goodbye", "good night"]
                        user_input = question.strip().lower().rstrip("!?. ")

                        if user_input in greetings:
                            if user_input in ["bye", "goodbye", "good night"]:
                                answer = "Goodbye! Have a great day!"
                            else:
                                answer = "Hello! How can I help you?"

                            sources = []

                        else:
                            answer, sources = web_chatbot(question)

                        st.markdown(answer)

                        if sources:
                            st.markdown("**🔗 References:**")

                            for source in sources:
                                st.markdown(
                                    f"- [{source['title']}]({source['url']})"
                                )

                    assistant_timestamp = datetime.now().strftime("%d-%m-%Y %I:%M %p")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "timestamp": assistant_timestamp,
                        "sources": sources
                    })

                    save_chat_message(
                        st.session_state.active_chat_id,
                        "assistant",
                        answer,
                        assistant_timestamp
                    )

                except Exception as e:
                    st.exception(e)