from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from utils.document_processor import DocumentProcessor
from utils.vector_store import VectorStore
from utils.local_llm import load_llm

PDF_PATH = "legal_docs/image_sample.png"
CHROMA_DB_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_PATH = "/home/mathavan/llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

def run_rag_chain(llm):
    print("\n--- Initializing RAG Chain ---")

    vector_store = VectorStore(persist_directory=CHROMA_DB_PATH, embedding_model_name=EMBEDDING_MODEL_NAME)
    vector_db = vector_store.load_vector_db()

    retriever = vector_db.as_retriever(search_kwargs={"k": 5})

    prompt_template = """
    Use the following pieces of context to answer the user's question.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    ----------------
    Context: {context}
    ----------------
    Question: {question}
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT},
    )

    while True:
        print("\n" + "="*50)
        query = input("Enter your question about the document (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        print("\nThinking...")
        result = qa_chain({"query": query})
        answer = result["result"]
        source_documents = result["source_documents"]

        print("\n--- Answer ---")
        print(answer.strip())
        print("\n--- Sources ---")
        if source_documents:
            for i, doc in enumerate(source_documents):
                print(f"Source {i+1}: Page {doc.metadata.get('page')}")
        else:
            print("No sources found.")

def main():
    doc_processor = DocumentProcessor()
    vector_store = VectorStore(persist_directory=CHROMA_DB_PATH, embedding_model_name=EMBEDDING_MODEL_NAME)

    texts = doc_processor.load_and_split(PDF_PATH)
    vector_store.create_vector_db(texts)

    llm = load_llm(LLM_MODEL_PATH)
    if llm:
        run_rag_chain(llm)

if __name__ == "__main__":
    main()
