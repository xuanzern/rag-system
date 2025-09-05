# RAG System Project

## Goal
Build a simple Retrieval-Augmented Generation (RAG) system that can answer questions based on a knowledge base of documents.

## Technical Requirements
- Use Python 3.10+
- Create and use a virtual environment named `venv`
- All dependencies should be in requirements.txt
- Use python-dotenv for environment variables
- Follow PEP 8 style guidelines

## Project Structure
rag-project/
├── venv/              # Virtual environment (gitignored)
├── .env               # Environment variables (gitignored)
├── .env.example       # Example environment file
├── .gitignore         # Git ignore file
├── requirements.txt   # Python dependencies
├── README.md          # Project documentation
├── src/
│   ├── init.py
│   ├── embeddings.py  # Embedding generation
│   ├── retriever.py   # Document retrieval logic
│   ├── generator.py   # Answer generation
│   └── rag.py         # Main RAG pipeline
├── data/
│   └── documents.txt  # Knowledge base
└── tests/
└── test_rag.py    # Unit tests

## Development Guidelines
1. Always activate venv before installing packages: `source venv/bin/activate`
2. Update requirements.txt when adding new packages: `pip freeze > requirements.txt`
3. Test each component independently before integration
4. Handle API errors gracefully
5. Add docstrings to all functions

## Current Task
Start by setting up the project structure and creating a basic RAG system that:
1. Loads documents from data/documents.txt
2. Creates embeddings using OpenAI's API
3. Implements cosine similarity search
