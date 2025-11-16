import streamlit as st
import os
from langchain_groq import ChatGroq 
from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
import time 

from dotenv import load_dotenv
load_dotenv()

## load the groq api key 
groq_api_key=os.environ['GROQ_API_KEY']

# use env var for model with a safe default (replace "gemma-7b" with a supported model if needed)
groq_model = os.getenv("GROQ_MODEL", "gemma-7b")

st.title("ChatGroq Demo")
llm = ChatGroq(groq_api_key=groq_api_key, model=groq_model, temperature=0) 

# Ensure vectorstore and related artifacts are initialized in session state
if "vector" not in st.session_state:
    try:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        loader = WebBaseLoader("https://en.wikipedia.org/wiki/Machine_learning")
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_docs = text_splitter.split_documents(docs)
        st.session_state.final_documents = final_docs
        st.session_state.vector = FAISS.from_documents(final_docs, st.session_state.embeddings)
    except Exception as e:
        st.error(f"Failed to initialize vectorstore: {e}")
        st.stop()

prompt=ChatPromptTemplate.from_template(
    """
    Answer the question based on the provided context only.
    Please provide the most accuarate response based on the question 
    <context>
    {context}
    <context>
    Question: {input}

    """
)

document_chain =create_stuff_documents_chain(llm,prompt)
retriever = st.session_state.vector.as_retriever()
retrieval_chain = create_retrieval_chain(retriever, document_chain)

prompt=st.text_input("Enter your question here:")

if prompt:
    start = time.process_time()
    try:
        response = retrieval_chain.invoke({"input": prompt})
        print("Response Time:", time.process_time() - start)
        st.write(response.get('answer', 'No answer returned.'))
    except Exception as e:
        st.error(f"Model request failed: {e}")
        response = None

# With a streamlit expander
if response:
    with st.expander("Document Similarity Search"):
        #Find the relevant chunks
        for i, doc in enumerate(response.get("context", [])):
            st.write(doc.page_content)
            st.write("----------------------")
