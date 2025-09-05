# Next Implementation Steps for RAG System

## 🚨 Priority 0: Foundation (Do This First!)

### Migrate to Vector Database
**Critical Issue**: Currently using in-memory numpy arrays - loses everything on restart!
**Impact**: Can't scale, no persistence, no production viability

#### Phase 1: Add Chroma DB (Development)
**Files to modify**: `src/retriever.py`, `requirements.txt`
```python
# Install: pip install chromadb
import chromadb
from chromadb.config import Settings

class DocumentRetriever:
    def __init__(self):
        # Replace numpy arrays with Chroma
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="./chroma_db"
        ))
        self.collection = self.client.get_or_create_collection("documents")
```

#### Phase 2: Add Abstraction Layer
**New file**: `src/vector_store.py`
```python
class VectorStore(ABC):
    @abstractmethod
    def add_documents(self, docs, embeddings, metadatas=None): pass
    
    @abstractmethod
    def search(self, query_embedding, top_k=5): pass

class ChromaStore(VectorStore):
    # Chroma implementation
    
class PineconeStore(VectorStore):
    # Pinecone implementation
```

#### Phase 3: Production Database Options
**For Scale**: Choose based on needs
- **Chroma**: Good for < 1M documents, local development
- **Pinecone**: Best for production, serverless, handles 100M+ vectors
- **Weaviate**: Self-hosted option with GraphQL
- **Qdrant**: Good performance, Rust-based

**Environment Variables to Add**:
```bash
VECTOR_DB_TYPE=chroma  # or pinecone, weaviate, qdrant
CHROMA_PERSIST_DIR=./chroma_db
PINECONE_API_KEY=your-key
PINECONE_ENVIRONMENT=us-east1-gcp
PINECONE_INDEX_NAME=rag-index
```

**Why This Is Priority 0**:
- Without persistence, you re-index everything on every restart
- Can't handle more than ~10,000 documents in memory
- No concurrent access possible
- No way to deploy to production

---

### Dockerize the Application
**Critical Issue**: Dependency management and deployment complexity
**Impact**: Simplifies deployment, ensures consistency across environments

#### Docker Setup Files Needed

**1. Dockerfile** (for the RAG application)
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY data/ ./data/

# Environment variables
ENV PYTHONUNBUFFERED=1

# Run the application
CMD ["python", "-m", "src.rag"]
```

**2. docker-compose.yml** (for multi-service setup)
```yaml
# Modern Compose Specification - no version field needed
services:
  rag-app:
    build: .
    container_name: rag-system
    env_file: .env
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./chroma_db:/app/chroma_db
    depends_on:
      - chroma
    restart: unless-stopped

  chroma:
    image: chromadb/chroma:latest
    container_name: chroma-db
    ports:
      - "8001:8000"
    volumes:
      - chroma_data:/chroma/chroma
    environment:
      - CHROMA_SERVER_AUTH_PROVIDER=chromadb.auth.token.TokenAuthServerProvider
      - CHROMA_SERVER_AUTH_CREDENTIALS_FILE=/chroma/server.htpasswd
    restart: unless-stopped

volumes:
  chroma_data:
```

**3. .dockerignore** (optimize build)
```
venv/
__pycache__/
*.pyc
.env
.git/
*.md
tests/
chroma_db/
```

**4. docker-compose.dev.yml** (development override)
```yaml
# Development override configuration
services:
  rag-app:
    build:
      context: .
      dockerfile: Dockerfile.dev
    volumes:
      - ./src:/app/src  # Mount source for hot reload
    environment:
      - DEBUG=True
```

**Benefits of Dockerization**:
- **Consistent Environment**: Same setup everywhere
- **Easy Deployment**: Single `docker-compose up`
- **Includes Dependencies**: Vector DB, Python, all libraries
- **Data Persistence**: Proper volume management
- **Scalability**: Easy to add more services

**Quick Start Commands**:
```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f rag-app

# Stop services
docker-compose down
```

---

## 🔴 Priority 1: Critical Improvements

### 1. Implement Proper Document Chunking
**Current Issue**: Documents split only by `\n\n`, breaks context mid-sentence
**File**: `src/retriever.py`
```python
# Add to retriever.py
def chunk_document(text: str, chunk_size: int = 512, overlap: int = 50):
    """Split documents into overlapping chunks"""
    # Implementation needed
```

### 2. Add Query Result Caching
**Current Issue**: Repeated queries hit API every time
**File**: `src/embeddings.py`
```python
# Add simple dict cache for embeddings
self.embedding_cache = {}  # In __init__
# Check cache before API call
```

### 3. Implement Retry with Exponential Backoff
**Current Issue**: API errors fail immediately
**Files**: `src/embeddings.py`, `src/generator.py`
```python
# Add retry logic for OpenAI API calls
max_retries = 3
base_delay = 1
```

## 🟡 Priority 2: Performance Optimizations

### 4. Add Batch Processing for Documents
**Current Issue**: Processing documents one by one
**File**: `src/retriever.py`
- Batch documents for embedding generation
- Process in chunks of 100 documents

### 5. Implement Similarity Score Threshold
**Current Issue**: Returns irrelevant documents with low scores
**File**: `src/retriever.py`
```python
MIN_SIMILARITY_THRESHOLD = 0.5  # Add to retrieve()
# Filter results below threshold
```

### 6. Add Basic Cost Tracking
**Current Issue**: No visibility into API costs
**File**: `src/rag.py`
- Track tokens used per query
- Log API calls and costs

## 🟢 Priority 3: Advanced Features

### 7. Add Source Attribution to Answers
**Current Issue**: Answers don't cite which documents were used
**File**: `src/generator.py`
- Modify prompt to include source references
- Return source indices with answers

### 8. Implement Hybrid Search (Optional)
**Current Issue**: Pure vector search misses exact matches
**File**: `src/retriever.py`
- Add BM25 keyword search
- Combine with vector similarity scores

### 9. Add Streaming Support for Large Documents
**Current Issue**: Memory issues with large document sets
**File**: `src/retriever.py`
- Process documents in streaming fashion
- Use generators instead of lists

## 📋 Quick Wins (< 1 hour each)

1. **Add environment variable validation** - Check all required vars on startup
2. **Add logging** - Replace print() with proper logging
3. **Add input validation** - Check for empty queries, oversized documents
4. **Add progress indicators** - Show progress when indexing many documents
5. **Add simple health check** - Verify API connection on startup

## 🧪 Testing Improvements

1. **Create integration tests** - Test with real API calls (use test API key)
2. **Add performance benchmarks** - Measure query speed, accuracy
3. **Create test document set** - Standard docs for consistent testing

## 📝 Implementation Order

**Week 1**: Complete Priority 1 items (1-3)

**Week 2**: Complete Priority 2 items (4-6)  

**Week 3**: Add testing and quick wins

**Week 4**: Consider Priority 3 advanced features

## 💡 Remember

- **KISS**: Start simple, iterate based on real usage
- **Test each change**: Don't break working system
- **Document changes**: Update technical docs as you go
- **Monitor costs**: Track API usage during development
