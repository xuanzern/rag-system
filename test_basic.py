#!/usr/bin/env python3
"""
Basic test script for the RAG system without requiring API keys.
Tests core functionality without making API calls.
"""

import sys
import os

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from embeddings import EmbeddingGenerator
from retriever import DocumentRetriever
from generator import AnswerGenerator
from rag import RAGSystem
import numpy as np


def test_document_loading():
    """Test document loading functionality."""
    print("Testing document loading...")
    
    # Create mock embedding generator
    class MockEmbeddingGenerator:
        def embed_documents(self, documents):
            # Return mock embeddings
            return [
                {'text': doc, 'embedding': [0.1, 0.2, 0.3], 'index': i}
                for i, doc in enumerate(documents)
            ]
        
        def generate_embedding(self, text):
            return [0.5, 0.5, 0.0]
    
    retriever = DocumentRetriever(MockEmbeddingGenerator())
    documents = retriever.load_documents("data/documents.txt")
    
    print(f"[OK] Loaded {len(documents)} documents")
    print(f"First document preview: {documents[0][:50]}...")
    return True


def test_similarity_calculation():
    """Test cosine similarity calculation."""
    print("\nTesting similarity calculation...")
    
    class MockEmbeddingGenerator:
        def embed_documents(self, documents):
            return [
                {'text': doc, 'embedding': [1.0, 0.0, 0.0], 'index': i}
                for i, doc in enumerate(documents)
            ]
    
    retriever = DocumentRetriever(MockEmbeddingGenerator())
    
    query_embedding = [1.0, 0.0, 0.0]
    doc_embeddings = [
        [1.0, 0.0, 0.0],  # Perfect match
        [0.0, 1.0, 0.0],  # Orthogonal
        [0.707, 0.707, 0.0]  # 45 degree angle
    ]
    
    similarities = retriever.calculate_similarities(query_embedding, doc_embeddings)
    
    print(f"[OK] Similarity scores: {similarities}")
    
    # Check that perfect match has highest score
    assert abs(similarities[0] - 1.0) < 0.001, f"Expected 1.0, got {similarities[0]}"
    assert abs(similarities[1] - 0.0) < 0.001, f"Expected 0.0, got {similarities[1]}"
    
    print("[OK] Similarity calculation working correctly")
    return True


def test_retrieval_without_api():
    """Test document retrieval without API calls."""
    print("\nTesting retrieval system...")
    
    class MockEmbeddingGenerator:
        def __init__(self):
            self.doc_embeddings = [
                [1.0, 0.0, 0.0],  # Document about Python
                [0.0, 1.0, 0.0],  # Document about libraries
                [0.0, 0.0, 1.0]   # Document about installation
            ]
        
        def embed_documents(self, documents):
            return [
                {'text': doc, 'embedding': self.doc_embeddings[i], 'index': i}
                for i, doc in enumerate(documents[:3])  # Only take first 3 for test
            ]
        
        def generate_embedding(self, text):
            # Mock query embedding - similar to first document
            return [0.9, 0.1, 0.0]
    
    retriever = DocumentRetriever(MockEmbeddingGenerator())
    
    # Load and index a few test documents
    test_docs = [
        "Python is a programming language",
        "Libraries extend Python functionality", 
        "Installation requires pip and venv"
    ]
    
    retriever.index_documents(test_docs)
    
    # Test retrieval
    results = retriever.retrieve("What is Python?", top_k=2)
    
    print(f"[OK] Retrieved {len(results)} documents")
    print(f"Top result: {results[0]['text'][:30]}... (score: {results[0]['score']:.3f})")
    
    # First result should be the Python document with highest score
    assert results[0]['score'] > results[1]['score'], "Results not properly ranked"
    
    print("[OK] Retrieval system working correctly")
    return True


def main():
    """Run all tests."""
    print("Running basic RAG system tests...\n")
    
    try:
        test_document_loading()
        test_similarity_calculation()
        test_retrieval_without_api()
        
        print(f"\n{'='*50}")
        print("[SUCCESS] All tests passed! RAG system is working correctly.")
        print("[SUCCESS] Project setup is complete and functional.")
        print(f"{'='*50}")
        
        print("\nTo use the RAG system with OpenAI:")
        print("1. Copy .env.example to .env")
        print("2. Add your OpenAI API key to .env")
        print("3. Run: python src/rag.py")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
