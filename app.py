
import streamlit as st
import chromadb
import ollama
import hashlib
import uuid

from pypdf import PdfReader
from io import BytesIO
from fastembed import TextEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Cardiology AI Assistant",
    page_icon="❤️",
    layout="wide"
)

st.markdown("""
<style>
    .main {
        max-width: 1100px;
        margin: auto;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    section[data-testid="stSidebar"] {
        background-color: #111827;
    }

    .main-title {
        text-align: center;
        font-size: 34px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        color: #9CA3AF;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2. LOAD MODELS AND DATABASE
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )


@st.cache_resource
def create_chroma_client():
    return chromadb.Client()


embedding_model = load_embedding_model()
chroma_client = create_chroma_client()


# --------------------------------------------------
# 3. INITIALIZE SESSION STATE
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

if "collection_name" not in st.session_state:
    st.session_state.collection_name = (
        "cardiology_" + st.session_state.session_id
    )

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "collection" not in st.session_state:
    st.session_state.collection = None

if "pdf_ready" not in st.session_state:
    st.session_state.pdf_ready = False

if "chats" not in st.session_state:
    first_chat_id = uuid.uuid4().hex

    st.session_state.chats = {
        first_chat_id: {
            "title": "New Chat",
            "messages": []
        }
    }

    st.session_state.active_chat_id = first_chat_id


# --------------------------------------------------
# 4. CHAT MANAGEMENT
# --------------------------------------------------

def create_new_chat():
    new_chat_id = uuid.uuid4().hex

    st.session_state.chats[new_chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.active_chat_id = new_chat_id


def delete_chat(chat_id):
    if chat_id in st.session_state.chats:
        del st.session_state.chats[chat_id]

    if not st.session_state.chats:
        create_new_chat()

    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = next(
            iter(st.session_state.chats)
        )


# --------------------------------------------------
# 5. PDF PROCESSING
# --------------------------------------------------

def process_pdf(pdf_bytes):

    reader = PdfReader(BytesIO(pdf_bytes))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    all_chunks = []
    all_metadata = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if not page_text:
            continue

        chunks = splitter.split_text(page_text)

        for chunk in chunks:
            all_chunks.append(chunk)

            all_metadata.append({
                "page": page_number
            })

    if not all_chunks:
        raise ValueError(
            "No readable text found in this PDF."
        )

    # Create embeddings in small batches
    embeddings = list(
        embedding_model.embed(
            all_chunks,
            batch_size=8
        )
    )

    embeddings = [
        embedding.tolist() for embedding in embeddings
    ]

    # Remove previous PDF collection
    try:
        chroma_client.delete_collection(
            st.session_state.collection_name
        )
    except Exception:
        pass

    # Create a new collection
    collection = chroma_client.create_collection(
        name=st.session_state.collection_name
    )

    ids = [
        f"chunk_{i}" for i in range(len(all_chunks))
    ]

    collection.add(
        ids=ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadata
    )

    return collection, len(reader.pages), len(all_chunks)


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("❤️ Cardiology AI")

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):
        create_new_chat()
        st.rerun()

    st.divider()

    st.subheader("Your Conversations")

    # Show newest conversations first
    chat_items = list(
        st.session_state.chats.items()
    )[::-1]

    for chat_id, chat in chat_items:

        col1, col2 = st.columns([5, 1])

        with col1:
            if st.button(
                chat["title"],
                key=f"open_{chat_id}",
                use_container_width=True
            ):
                st.session_state.active_chat_id = chat_id
                st.rerun()

        with col2:
            if st.button(
                "✕",
                key=f"delete_{chat_id}"
            ):
                delete_chat(chat_id)
                st.rerun()

    st.divider()

    st.subheader("Upload your PDF")

    uploaded_file = st.file_uploader(
        "Choose a cardiology PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        current_hash = hashlib.md5(
            pdf_bytes
        ).hexdigest()

        if current_hash != st.session_state.pdf_hash:

            with st.spinner(
                "Reading PDF and creating embeddings..."
            ):

                try:
                    collection, pages, chunks = process_pdf(
                        pdf_bytes
                    )

                    st.session_state.collection = collection
                    st.session_state.pdf_hash = current_hash
                    st.session_state.pdf_ready = True

                    # Start fresh conversations for a new PDF
                    st.session_state.chats = {}

                    create_new_chat()

                    st.success("PDF uploaded successfully!")

                    st.info(f"Total pages: {pages}")
                    st.info(f"Total chunks: {chunks}")

                except Exception as e:

                    st.session_state.pdf_ready = False

                    st.error(
                        f"PDF processing failed: {e}"
                    )

        else:
            st.success("Your PDF is ready!")

    elif st.session_state.pdf_ready:
        st.info("Your uploaded PDF is ready for this session.")

    st.divider()

    st.caption("Model: Gemma 3:1B")
    st.caption("Embeddings: FastEmbed")
    st.caption("Database: ChromaDB")


# --------------------------------------------------
# 7. MAIN CHAT SCREEN
# --------------------------------------------------

st.markdown(
    '<div class="main-title">❤️ Cardiology Expert Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Ask questions from your uploaded cardiology PDF</div>',
    unsafe_allow_html=True
)


# Get the active conversation
active_chat = st.session_state.chats[
    st.session_state.active_chat_id
]


# --------------------------------------------------
# 8. DISPLAY OLD MESSAGES
# --------------------------------------------------

for message in active_chat["messages"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View PDF Sources"):

                    for i, source in enumerate(
                        sources, start=1
                    ):

                        st.markdown(
                            f"**Source {i} — Page {source['page']}**"
                        )

                        st.write(source["text"])

                        st.divider()


# --------------------------------------------------
# 9. STARTER QUESTIONS
# --------------------------------------------------

if (
    not active_chat["messages"]
    and st.session_state.pdf_ready
):

    st.markdown("### What would you like to know?")

    st.write("Try asking:")

    st.write("- What is hypertension?")
    st.write("- Explain coronary artery disease.")
    st.write("- What are the risk factors for heart disease?")
    st.write("- How does atherosclerosis lead to a heart attack?")


if not st.session_state.pdf_ready:

    st.info(
        "Please upload your cardiology PDF from the sidebar to start chatting."
    )


# --------------------------------------------------
# 10. CHAT INPUT AND RAG
# --------------------------------------------------

question = st.chat_input(
    "Ask your cardiology question..."
    if st.session_state.pdf_ready
    else "Upload a PDF to start chatting"
)

if question and st.session_state.pdf_ready:

    active_chat = st.session_state.chats[
        st.session_state.active_chat_id
    ]

    # Set conversation title from first question
    if not active_chat["messages"]:

        active_chat["title"] = (
            question[:35] + "..."
            if len(question) > 35
            else question
        )

    # Save user question
    active_chat["messages"].append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    try:

        # --------------------------------------------------
        # 11. CREATE QUESTION EMBEDDING
        # --------------------------------------------------

        query_embedding = list(
            embedding_model.query_embed(question)
        )[0].tolist()


        # --------------------------------------------------
        # 12. RETRIEVE RELEVANT CHUNKS
        # --------------------------------------------------

        collection = st.session_state.collection

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(5, collection.count())
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        context_parts = []
        sources = []

        for i, document in enumerate(documents):

            page_number = metadatas[i]["page"]

            context_parts.append(
                f"[Page {page_number}]\n{document}"
            )

            sources.append({
                "page": page_number,
                "text": document
            })

        context = "\n\n".join(context_parts)


        # --------------------------------------------------
        # 13. BUILD MODEL MESSAGES
        # --------------------------------------------------

        system_prompt = f"""
You are a helpful Cardiology Expert Assistant.

Answer the user's question using the PDF context below.

RULES:

1. Use the provided PDF context as your main source.
2. Explain concepts in simple English.
3. Give step-by-step explanations when needed.
4. Use headings and bullet points where useful.
5. Do not invent medical facts or unsupported details.
6. If the answer is not available in the PDF, clearly say so.
7. Distinguish risk factors from complications and symptoms.
8. Do not diagnose the user or prescribe medicines.
9. This assistant is for educational purposes only.

PDF CONTEXT:

{context}
"""

        model_messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        # Include recent conversation history
        previous_messages = active_chat["messages"][:-1][-6:]

        for old_message in previous_messages:

            model_messages.append({
                "role": old_message["role"],
                "content": old_message["content"]
            })

        # Add current question
        model_messages.append({
            "role": "user",
            "content": question
        })


        # --------------------------------------------------
        # 14. GENERATE STREAMING ANSWER
        # --------------------------------------------------

        with st.chat_message("assistant"):

            answer_placeholder = st.empty()

            full_answer = ""

            with st.spinner("Gemma is thinking..."):

                response = ollama.chat(
                    model="gemma3:1b",
                    messages=model_messages,
                    stream=True
                )

                for chunk in response:

                    content = chunk["message"]["content"]

                    full_answer += content

                    answer_placeholder.markdown(
                        full_answer + "▌"
                    )

            answer_placeholder.markdown(full_answer)

            # Display sources
            if sources:

                with st.expander("View PDF Sources"):

                    for i, source in enumerate(
                        sources, start=1
                    ):

                        st.markdown(
                            f"**Source {i} — Page {source['page']}**"
                        )

                        st.write(source["text"])

                        st.divider()


        # --------------------------------------------------
        # 15. SAVE ASSISTANT ANSWER
        # --------------------------------------------------

        active_chat["messages"].append({
            "role": "assistant",
            "content": full_answer,
            "sources": sources
        })


    except Exception as e:

        error_message = (
            f"Sorry, something went wrong: {str(e)}"
        )

        with st.chat_message("assistant"):
            st.error(error_message)

        active_chat["messages"].append({
            "role": "assistant",
            "content": error_message,
            "sources": []
        })


# --------------------------------------------------
# 16. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational purpose only. This AI assistant is not a substitute "
    "for professional medical advice, diagnosis, or treatment."
)
