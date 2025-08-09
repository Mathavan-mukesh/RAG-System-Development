import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

class VectorStore:
    def __init__(self, persist_directory="chroma_db", embedding_model_name="all-MiniLM-L6-v2"):
        self.persist_directory = persist_directory
        self.embedding_model_name = embedding_model_name
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model_name)

    def create_vector_db(self, documents):
        if os.path.exists(self.persist_directory):
            print("Vector database already exists. Skipping creation.")
            return
        vector_db = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        vector_db.persist()
        print("Vector database created successfully.")

    def load_vector_db(self):
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError("Vector database directory does not exist. Please create it first.")
        return Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
