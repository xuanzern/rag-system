"""
Main RAG (Retrieval-Augmented Generation) pipeline.
Combines document retrieval with answer generation.
"""

import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from embeddings import EmbeddingGenerator
from retriever import DocumentRetriever
from generator import AnswerGenerator

# Load environment variables
load_dotenv()


class RAGSystem:
    """Complete RAG system that combines retrieval and generation."""
    
    def __init__(self, documents_path: str = None, 
                 embedding_model: str = None,
                 chat_model: str = None,
                 api_key: str = None):
        """
        Initialize the RAG system.
        
        Args:
            documents_path: Path to documents file
            embedding_model: OpenAI embedding model name
            chat_model: OpenAI chat model name
            api_key: OpenAI API key
        """
        self.documents_path = documents_path or "data/documents.txt"
        
        # Initialize components
        self.embedding_generator = EmbeddingGenerator(
            model=embedding_model,
            api_key=api_key
        )
        self.retriever = DocumentRetriever(self.embedding_generator)
        self.generator = AnswerGenerator(
            model=chat_model,
            api_key=api_key
        )
        
        # Load and index documents if path exists
        if os.path.exists(self.documents_path):
            self.load_documents()
    
    def load_documents(self, file_path: str = None):
        """
        Load and index documents from file.
        
        Args:
            file_path: Optional path to documents file
        """
        path = file_path or self.documents_path
        documents = self.retriever.load_documents(path)
        self.retriever.index_documents(documents)
        print(f"Loaded and indexed documents from: {path}")
    
    def ask(self, question: str, top_k: int = None, 
            include_sources: bool = True) -> Dict[str, Any]:
        """
        Ask a question and get an answer using RAG.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source information
            
        Returns:
            Dictionary with answer and metadata
        """
        if not self.retriever.documents:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        top_k = top_k or int(os.getenv("TOP_K_RESULTS", 5))
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(question, top_k)
        
        if not retrieved_docs:
            return {
                'answer': "I couldn't find any relevant information to answer your question.",
                'sources': [],
                'retrieved_docs': []
            }
        
        # Generate answer
        if include_sources:
            result = self.generator.generate_with_sources(question, retrieved_docs)
        else:
            context = self.retriever.get_context(question, top_k)
            result = self.generator.generate_answer(question, context)
            result['sources'] = []
        
        result['retrieved_docs'] = retrieved_docs
        result['question'] = question
        
        return result
    
    def get_document_count(self) -> int:
        """
        Get the number of indexed documents.
        
        Returns:
            Number of documents
        """
        return len(self.retriever.documents)
    
    def search_documents(self, query: str, top_k: int = None) -> Dict[str, Any]:
        """
        Search documents without generating an answer.
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary with retrieved documents and scores
        """
        top_k = top_k or int(os.getenv("TOP_K_RESULTS", 5))
        retrieved_docs = self.retriever.retrieve(query, top_k)
        
        return {
            'query': query,
            'results': retrieved_docs,
            'count': len(retrieved_docs)
        }


def main():
    """Example usage of the RAG system."""
    try:
        # Initialize RAG system
        rag = RAGSystem()
        
        if rag.get_document_count() == 0:
            print("No documents found. Please add documents to data/documents.txt")
            return
        
        print(f"RAG System initialized with {rag.get_document_count()} documents")
        print("\nYou can now ask questions. Type 'quit' to exit.\n")
        
        while True:
            question = input("Question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            
            if not question:
                continue
            
            print("\nThinking...")
            result = rag.ask(question)
            
            print(f"\nAnswer: {result['answer']}")
            
            if result.get('sources'):
                print(f"\nSources used ({len(result['sources'])}):")
                for i, source in enumerate(result['sources'], 1):
                    print(f"{i}. Score: {source['score']:.3f} - {source['text_preview']}")
            
            print("\n" + "-"*50 + "\n")
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
