"""
Embedding generation module for RAG system.
Handles text embedding using OpenAI's API.
"""

import os
from typing import List, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class EmbeddingGenerator:
    """Generates embeddings for text using OpenAI's embedding API."""
    
    def __init__(self, model: str = None, api_key: str = None):
        """
        Initialize the embedding generator.
        
        Args:
            model: OpenAI embedding model to use
            api_key: OpenAI API key
        """
        self.model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.api_key)
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding
        """
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            raise Exception(f"Error generating embedding: {str(e)}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings (each embedding is a list of floats)
        """
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            raise Exception(f"Error generating embeddings: {str(e)}")
    
    def embed_documents(self, documents: List[str]) -> List[Dict[str, Any]]:
        """
        Embed documents and return with metadata.
        
        Args:
            documents: List of document texts
            
        Returns:
            List of dictionaries with 'text', 'embedding', and 'index' keys
        """
        embeddings = self.generate_embeddings(documents)
        
        embedded_docs = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            embedded_docs.append({
                'text': doc,
                'embedding': embedding,
                'index': i
            })
        
        return embedded_docs
