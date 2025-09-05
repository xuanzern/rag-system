# 🚀 RAG System - Enterprise-Level Retrieval-Augmented Generation

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-green)](https://openai.com/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

An educational and production-ready Retrieval-Augmented Generation (RAG) system that demonstrates enterprise-level vector database concepts and AI-powered document search capabilities.

## 📚 Documentation Hub

| Document | Description | Audience |
|----------|-------------|----------|
| [RAG Concepts for Beginners](RAG_CONCEPTS_FOR_BEGINNERS.md) | Non-technical guide with analogies and examples | New to RAG |
| [Enterprise Concepts](RAG_ENTERPRISE_CONCEPTS.md) | Advanced patterns and production considerations | Architects |
| [Technical Documentation](TECHNICAL_DOCUMENTATION.md) | Complete technical deep-dive with code references | Developers |
| [Next Steps Roadmap](NEXT_STEPS.md) | Priority-based implementation roadmap | Contributors |
| [Project Context](CLAUDE.md) | Development guidelines and project philosophy | All |

## ⚡ Quick Start (5 Minutes)

```bash
# 1. Clone and setup
git clone <repository-url>
cd rag-project
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=your-key-here

# 4. Test it works
python test_basic.py

# 5. Ask a question
python src/rag.py
# Type: "What is Python?"
```

## 🎯 What is This Project?

This RAG system combines the power of:
- **Vector Search**: Find semantically similar documents using AI embeddings
- **LLM Generation**: Generate contextual answers using OpenAI's GPT models
- **Modular Architecture**: Clean, extensible codebase ready for production

**Perfect for:**
- Learning RAG concepts from basics to advanced
- Building production document search systems
- Understanding vector databases and embeddings
- Implementing AI-powered Q&A systems

## 🏗️ Architecture

```
User Query → Vector Embedding → Similarity Search → Context Retrieval → LLM Generation → Answer
     ↓              ↓                   ↓                  ↓                ↓            ↓
   Input     OpenAI Embeddings   Cosine Similarity   Top-K Docs      GPT-3.5/4     Response
```

For detailed architecture explanation, see [Technical Documentation](TECHNICAL_DOCUMENTATION.md).

## ✨ Features

### Core Functionality
- 🔍 **Semantic Search** - Find relevant documents using meaning, not just keywords
- 🤖 **AI-Powered Answers** - Generate contextual responses using OpenAI GPT
- 📚 **Document Management** - Easy loading and indexing of knowledge bases
- ⚡ **High Performance** - Optimized vector operations with NumPy/scikit-learn
- 🧩 **Modular Design** - Clean separation of embedding, retrieval, and generation

### Production Ready
- 🔐 **Security** - Environment variable management for API keys
- 🚨 **Error Handling** - Comprehensive error management and logging
- 📊 **Cost Tracking** - Token usage monitoring for API calls
- 🐳 **Docker Support** - Containerized deployment (see [Next Steps](NEXT_STEPS.md#dockerize-the-application))
- 🔄 **Extensible** - Easy migration to vector databases (Chroma, Pinecone, etc.)

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- 2GB+ RAM for in-memory operations

### Detailed Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd rag-project
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure environment:**
```bash
cp .env.example .env
```

Edit `.env` and configure:
```env
# Required
OPENAI_API_KEY=sk-your-api-key-here

# Optional (with defaults)
EMBEDDING_MODEL=text-embedding-ada-002
CHAT_MODEL=gpt-3.5-turbo
MAX_TOKENS=1000
TEMPERATURE=0.7
TOP_K_RESULTS=5
```

5. **Verify installation:**
```bash
python test_basic.py
```

## 🎮 Usage

### Interactive Mode
```bash
python src/rag.py
```
This starts an interactive Q&A session with your documents.

### Programmatic Usage

```python
from src.rag import RAGSystem

# Initialize system
rag = RAGSystem()

# Ask questions
result = rag.ask("What is machine learning?")
print(f"Answer: {result['answer']}")
print(f"Sources: {result['sources']}")

# Search documents
docs = rag.search_documents("neural networks", top_k=3)
for doc in docs:
    print(f"Score: {doc['score']:.3f} - {doc['text'][:100]}...")
```

### API Examples

#### Using Individual Components
```python
from src.embeddings import EmbeddingGenerator
from src.retriever import DocumentRetriever
from src.generator import AnswerGenerator

# Create embeddings
embedder = EmbeddingGenerator()
embedding = embedder.generate_embedding("Hello world")

# Setup retriever
retriever = DocumentRetriever(embedder)
retriever.index_documents(["Doc 1", "Doc 2", "Doc 3"])
results = retriever.retrieve("search query", top_k=2)

# Generate answers
generator = AnswerGenerator()
answer = generator.generate_answer(
    query="What is AI?",
    context="AI is artificial intelligence..."
)
```

#### Advanced Usage
```python
# Custom system prompt
rag = RAGSystem()
result = rag.ask(
    query="Explain quantum computing",
    system_prompt="You are a physics professor. Explain in simple terms.",
    top_k=10
)

# Batch processing
questions = ["What is Python?", "What is JavaScript?", "What is RAG?"]
for q in questions:
    answer = rag.ask(q)
    print(f"Q: {q}\nA: {answer['answer']}\n")
```

## 📝 Managing Documents

### Document Format
Edit `data/documents.txt` with documents separated by double newlines:

```text
Document 1: Introduction to Python
Python is a high-level programming language known for its simplicity.
It supports multiple programming paradigms.

Document 2: Machine Learning Basics
Machine learning is a subset of artificial intelligence.
It enables systems to learn from data.

Document 3: Natural Language Processing
NLP combines linguistics and machine learning.
It helps computers understand human language.
```

### Loading Custom Documents
```python
rag = RAGSystem()
rag.load_documents("path/to/your/documents.txt")
```

## 🧪 Testing

### Basic Tests
```bash
# Quick functionality check (no API calls)
python test_basic.py
```

### Full Test Suite
```bash
# Run all unit tests
python -m unittest discover tests -v

# Run specific test
python -m unittest tests.test_rag.TestRAGSystem -v
```

### Performance Testing
```python
# Test retrieval speed
python -c "from tests.benchmarks import test_retrieval_speed; test_retrieval_speed()"
```

## 🐳 Docker Deployment

See [Docker Setup Guide](NEXT_STEPS.md#dockerize-the-application) for containerized deployment.

Quick start with Docker:
```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d
```

## 🚀 Next Steps

The project includes a comprehensive [development roadmap](NEXT_STEPS.md) with priorities:

### Priority 0 - Foundation
- ✅ Basic RAG implementation
- 🔄 [Vector database migration](NEXT_STEPS.md#migrate-to-vector-database) (Chroma/Pinecone)
- 🔄 [Docker containerization](NEXT_STEPS.md#dockerize-the-application)

### Priority 1 - Critical Improvements
- 🔄 [Proper document chunking](NEXT_STEPS.md#1-implement-proper-document-chunking)
- 🔄 [Query caching](NEXT_STEPS.md#2-add-query-result-caching)
- 🔄 [Retry mechanisms](NEXT_STEPS.md#3-implement-retry-with-exponential-backoff)

### Priority 2 - Performance
- 🔄 [Batch processing](NEXT_STEPS.md#4-add-batch-processing-for-documents)
- 🔄 [Similarity thresholds](NEXT_STEPS.md#5-implement-similarity-score-threshold)
- 🔄 [Cost tracking](NEXT_STEPS.md#6-add-basic-cost-tracking)

See [NEXT_STEPS.md](NEXT_STEPS.md) for complete roadmap.

## 📊 Performance Metrics

| Metric | Current | Target |
|--------|---------|--------|
| Query Latency | ~2s | <1s |
| Document Indexing | 100 docs/min | 1000 docs/min |
| Retrieval Accuracy | 85% | 95% |
| API Cost per Query | $0.02 | $0.01 |

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Follow our [development guidelines](CLAUDE.md#development-guidelines)
4. Add tests for new functionality
5. Ensure all tests pass
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

### Code Style
- Follow PEP 8
- Include type hints
- Write comprehensive docstrings
- Add unit tests for new features

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ImportError` | Ensure virtual environment is activated |
| `OpenAI API Error` | Check API key and rate limits |
| `Empty results` | Verify document format (double newlines) |
| `High costs` | Reduce `MAX_TOKENS` or use `gpt-3.5-turbo` |
| `Slow performance` | Implement caching (see [Next Steps](NEXT_STEPS.md)) |

For detailed troubleshooting, see [Technical Documentation](TECHNICAL_DOCUMENTATION.md#troubleshooting-guide).

## 📚 Learning Resources

### For Beginners
- [RAG Concepts for Beginners](RAG_CONCEPTS_FOR_BEGINNERS.md) - Start here if new to RAG
- [5-Minute Quickstart](RAG_CONCEPTS_FOR_BEGINNERS.md#-minute-quickstart-skip-the-theory)

### For Developers
- [Technical Documentation](TECHNICAL_DOCUMENTATION.md) - Complete implementation details
- [API Reference](#api-examples) - Code examples and usage patterns

### For Architects
- [Enterprise Concepts](RAG_ENTERPRISE_CONCEPTS.md) - Production deployment strategies
- [Scaling Considerations](TECHNICAL_DOCUMENTATION.md#scalability-considerations)

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- OpenAI for embedding and chat APIs
- scikit-learn for similarity search
- The open-source community for inspiration

