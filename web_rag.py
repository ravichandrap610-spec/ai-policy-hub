import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. Set your Gemini API Key
# Replace "YOUR_GEMINI_API_KEY" with your working API key
os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6IEZpv3cgMK9ZR9kSLVECDMcWxlr17vX718XNLIRkhCeg"

# 2. Configure the Streamlit Web Application Page Layout
st.set_page_config(page_title="AI PDF Intelligence Hub", page_icon="📊", layout="centered")
st.title("📊 AI PDF Intelligence Hub")
st.write("Upload any PDF document to query its contents using local embeddings and Gemini.")

# 3. Setup Persistent Session States for Web Rerenders
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None

# Initialize the Local Embedding Model Once to Save Memory
if "embeddings" not in st.session_state:
    with st.spinner("Initializing Local Embedding Engine (Please wait)..."):
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Web UI Component: File Uploader Widget
uploaded_file = st.file_uploader("Choose a PDF file from your computer", type=["pdf"])

# 5. Document Processing Block (Runs automatically upon file upload)
if uploaded_file is not None:
    current_filename = uploaded_file.name
    
    # Process only if a new file is uploaded or pipeline is empty
    if st.session_state.processed_filename != current_filename:
        with st.spinner(f"Processing '{current_filename}'..."):
            # Save the uploaded file temporarily to the local disk
            temp_file_path = os.path.join("C:\\aidairy", "temp_upload.pdf")
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Step 1: Load the PDF
            loader = PyPDFLoader(temp_file_path)
            docs = loader.load()
            
            # Step 2: Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_documents(docs)
            
            # Step 3 & 4: Index chunks locally into the FAISS Vector Database
            vector_store = FAISS.from_documents(chunks, st.session_state.embeddings)
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            
            # Step 5: Initialize the Core Gemini LLM model
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
            
            # Step 6: Define Prompt Template
            system_prompt = (
                "You are an expert document analysis assistant.\n"
                "Answer the user's question using ONLY the provided document context below.\n"
                "If you do not know the answer based on the context, say that you cannot find it.\n\n"
                "Context:\n{context}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])
            
            # Format function for retrieved text strings
            def format_docs(retrieved_documents):
                return "\n\n".join(doc.page_content for doc in retrieved_documents)
            
            # Step 7: Build the LCEL Pipeline Chain
            st.session_state.rag_pipeline = (
                {"context": retriever | format_docs, "input": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            # Update session state flags
            st.session_state.processed_filename = current_filename
            st.success(f"Successfully indexed '{current_filename}'! Ready for questions.")
            
            # Clean up the temporary file from the disk safely
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

# 6. Web UI Component: Interactive Text Box for Querying the Active PDF
if st.session_state.rag_pipeline is not None:
    st.write("---")
    user_query = st.text_input("Ask a question about your uploaded document:")
    
    if user_query:
        with st.spinner("Searching document layout and generating answer..."):
            try:
                # Invoke the active pipeline using the user input string
                answer = st.session_state.rag_pipeline.invoke(user_query)
                st.markdown(f"**AI Response:**\n{answer}")
            except Exception as e:
                st.error(f"An error occurred during generation: {e}")
else:
    st.info("Please upload a PDF document above to activate the AI generation interface.")
