Multi-Modal Legal RAG Chatbot

This project is a Retrieval-Augmented Generation (RAG) system designed to answer questions based on a collection of legal documents. The system is "multi-modal," meaning it can process and understand information from various file formats, including text from PDFs, images (via OCR), and structured data from tables. It leverages a local Large Language Model (LLM) to provide answers with source references.
Features

    Multi-Modal Document Processing: Handles various file types, including PDFs and images (e.g., PNG, JPG).

    Optical Character Recognition (OCR): Automatically extracts text from images, allowing the system to "read" scanned documents or images with text.

    Local LLM Integration: Uses LlamaCpp to run a local language model, ensuring privacy and reducing reliance on external APIs.

    Persistent Vector Database: Employs ChromaDB to store document embeddings, allowing for efficient retrieval and skipping document processing on subsequent runs.

    Extensible Architecture: The modular design with separate files for document processing, LLM loading, and vector storage makes it easy to extend or swap components.

Prerequisites

Before running the project, ensure you have the following installed on your system:

    Python 3.8+

    Tesseract OCR: This is a system-level dependency required for the OCR functionality.

For Debian/Ubuntu-based systems, you can install it with:

sudo apt update
sudo apt install tesseract-ocr

Installation

    Clone the repository (if applicable):

    git clone [your-repo-link]
    cd [your-project-directory]

    Create and activate a virtual environment:

    python -m venv venv
    source venv/bin/activate

    Install the required Python libraries:

    pip install -r requirements.txt

    Download a Local LLM:
    You need to download a Llama GGUF model file and place it at the path specified in utils/local_llm.py. For example:

        Model: tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

        Path: /home/mathavan/llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

Usage

    Run the main script:

    python main.py

    Provide a document path:
    The first time you run the script, it will prompt you for the path to a document (e.g., legal_docs/image_sample.png or legal_docs/data.pdf).

    Ask a question:
    After the vector database is created and the LLM is loaded, the script will enter an interactive loop. You can now type in questions related to the document content. The system will provide an answer along with the source document details.

    Example questions:

        "What is the duration of the confidentiality obligation?"

        "What are the terms of payment?"

Project Structure

.
├── main.py
├── requirements.txt
└── utils/
    ├── document_processor.py
    ├── local_llm.py
    └── vector_store.py

