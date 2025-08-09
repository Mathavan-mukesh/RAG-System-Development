import os
from unstructured.partition.auto import partition
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class DocumentProcessor:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def load_and_split(self, file_path):
        """
        Loads a document using unstructured, handles various formats (PDF, images, etc.),
        and splits the content into chunks.
        """
        if not os.path.exists(file_path):
            print(f"Error: The file '{file_path}' was not found.")
            return []

        print(f"Processing document from {file_path}...")
        
        # Use unstructured's auto-partition to handle PDFs, images, and tables
        elements = partition(filename=file_path)

        # Convert the elements into a single string
        raw_text = "\n\n".join([str(el) for el in elements])
        
        # Create a single LangChain Document from the processed text
        document = Document(page_content=raw_text, metadata={"source": file_path})

        # Split the documents into chunks
        texts = self.text_splitter.split_documents([document])
        print(f"Created {len(texts)} chunks from the document.")
        return texts
