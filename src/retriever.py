"""
Document retrieval module for RAG system.
Implements cosine similarity search for finding relevant documents.
"""

import os
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from embeddings import EmbeddingGenerator

# Load environment variables
load_dotenv()


class DocumentRetriever:
    """Retrieves relevant documents using cosine similarity search."""
    
    def __init__(self, embedding_generator: EmbeddingGenerator = None):
        """
        Initialize the document retriever.
        
        Args:
            embedding_generator: Instance of EmbeddingGenerator
        """
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        self.documents = []
        self.embeddings = []
        
    def load_documents(self, file_path: str) -> List[str]:
        """
        Load documents from a text file.
        
        Args:
            file_path: Path to the documents file
            
        Returns:
            List of document texts
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read().strip()
                # Split by double newlines to separate documents
                documents = [doc.strip() for doc in content.split('\n\n') if doc.strip()]
                return documents
        except FileNotFoundError:
            raise FileNotFoundError(f"Documents file not found: {file_path}")
        except Exception as e:
            raise Exception(f"Error loading documents: {str(e)}")
    
    def index_documents(self, documents: List[str]):
        """
        Index documents by generating embeddings.
        
        Args:
            documents: List of document texts to index
        """
        print(f"Indexing {len(documents)} documents...")
        
        # Store documents
        self.documents = documents
        
        # Generate embeddings
        embedded_docs = self.embedding_generator.embed_documents(documents)
        self.embeddings = [doc['embedding'] for doc in embedded_docs]
        
        print(f"Successfully indexed {len(self.documents)} documents")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant documents for a query.
        
        Args:
            query: Query text
            top_k: Number of documents to retrieve
            
        Returns:
            List of dictionaries with 'text', 'score', and 'index' keys
        """
        if not self.documents:
            raise ValueError("No documents indexed. Call index_documents() first.")
        
        top_k = top_k or int(os.getenv("TOP_K_RESULTS", 5))
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Calculate similarities
        similarities = self.calculate_similarities(query_embedding, self.embeddings)
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'text': self.documents[idx],
                'score': similarities[idx],
                'index': idx
            })
        
        return results
    
    def calculate_similarities(self, query_embedding: List[float], 
                             document_embeddings: List[List[float]]) -> np.ndarray:
        """
        Calculate cosine similarities between query and document embeddings.
        
        Args:
            query_embedding: Query embedding vector
            document_embeddings: List of document embedding vectors
            
        Returns:
            Array of similarity scores
        """
        query_vector = np.array(query_embedding).reshape(1, -1)
        doc_matrix = np.array(document_embeddings)
        
        similarities = cosine_similarity(query_vector, doc_matrix)[0]
        return similarities
    
    def get_context(self, query: str, top_k: int = None) -> str:
        """
        Get concatenated context from top-k relevant documents.
        
        Args:
            query: Query text
            top_k: Number of documents to retrieve
            
        Returns:
            Concatenated text from retrieved documents
        """
        results = self.retrieve(query, top_k)
        context_parts = []
        
        for i, result in enumerate(results, 1):
            context_parts.append(f"Document {i}:\n{result['text']}")
        
        return "\n\n".join(context_parts)
