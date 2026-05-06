from dotenv import load_dotenv
import streamlit as st
import os

from pypdf import PdfReader
from langchain_text_splitters import CharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq                              # ✅ Groq LLM

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain

from htmlTemplate import css, bot_template, user_template


# ── 1. Extract text from all uploaded PDFs ──────────────────────────────────
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


# ── 2. Split text into manageable chunks ────────────────────────────────────
def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


# ── 3. Create vector store using HuggingFace embeddings ─────────────────────
def get_vectorstore(text_chunks):
    # all-MiniLM-L6-v2: lightweight (~90MB), fast, great for semantic search
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore


# ── 4. Build conversation chain with Groq ───────────────────────────────────
def get_conversation_chain(vectorstore):
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0.5,
    )

    memory = ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain


# ── 5. Handle user question and display chat ─────────────────────────────────
def handle_userinput(user_question):
    response = st.session_state.conversation({'question': user_question})
    st.session_state.chat_history = response['chat_history']

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:  # even = user message
            st.write(user_template.replace("{{MSG}}", message.content),
                     unsafe_allow_html=True)
        else:            # odd = bot message
            st.write(bot_template.replace("{{MSG}}", message.content),
                     unsafe_allow_html=True)


# ── 6. Main Streamlit app ────────────────────────────────────────────────────
def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.header("Chat with multiple PDFs 📚")
    user_question = st.text_input("Ask a question about your documents:")

    if user_question:
        if st.session_state.conversation is None:
            st.warning("⚠️ Please upload and process your PDFs first using the sidebar.")
        else:
            handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on Process",
            accept_multiple_files=True
        )
        if st.button("Process"):
            if not pdf_docs:
                st.error("Please upload at least one PDF before processing.")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    vectorstore = get_vectorstore(text_chunks)
                    st.session_state.conversation = get_conversation_chain(vectorstore)
                st.success("✅ Done! You can now ask questions.")


if __name__ == '__main__':
    main()