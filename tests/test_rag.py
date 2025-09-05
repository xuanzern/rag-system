"""
Unit tests for the RAG system components.
"""

import unittest
from unittest.mock import patch, MagicMock
import os
import sys

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from embeddings import EmbeddingGenerator
from retriever import DocumentRetriever
from generator import AnswerGenerator
from rag import RAGSystem


class TestEmbeddingGenerator(unittest.TestCase):
    """Test cases for EmbeddingGenerator class."""
    
    @patch('openai.Embedding.create')
    def test_generate_embedding(self, mock_create):
        """Test single embedding generation."""
        mock_create.return_value = {
            'data': [{'embedding': [0.1, 0.2, 0.3]}]
        }
        
        generator = EmbeddingGenerator(api_key="test-key")
        result = generator.generate_embedding("test text")
        
        self.assertEqual(result, [0.1, 0.2, 0.3])
        mock_create.assert_called_once()
    
    @patch('openai.Embedding.create')
    def test_generate_embeddings_multiple(self, mock_create):
        """Test multiple embeddings generation."""
        mock_create.return_value = {
            'data': [
                {'embedding': [0.1, 0.2, 0.3]},
                {'embedding': [0.4, 0.5, 0.6]}
            ]
        }
        
        generator = EmbeddingGenerator(api_key="test-key")
        result = generator.generate_embeddings(["text1", "text2"])
        
        expected = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        self.assertEqual(result, expected)


class TestDocumentRetriever(unittest.TestCase):
    """Test cases for DocumentRetriever class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_embedding_generator = MagicMock()
        self.retriever = DocumentRetriever(self.mock_embedding_generator)
    
    def test_calculate_similarities(self):
        """Test similarity calculation."""
        query_embedding = [1.0, 0.0, 0.0]
        doc_embeddings = [
            [1.0, 0.0, 0.0],  # Should be most similar
            [0.0, 1.0, 0.0],  # Should be less similar
            [0.5, 0.5, 0.0]   # Should be moderately similar
        ]
        
        similarities = self.retriever.calculate_similarities(query_embedding, doc_embeddings)
        
        # First document should be most similar (cosine similarity = 1.0)
        self.assertAlmostEqual(similarities[0], 1.0, places=5)
        # Second document should be least similar (cosine similarity = 0.0)
        self.assertAlmostEqual(similarities[1], 0.0, places=5)
        # Third document should be moderately similar
        self.assertGreater(similarities[2], 0.0)
        self.assertLess(similarities[2], 1.0)
    
    def test_index_documents(self):
        """Test document indexing."""
        documents = ["doc1", "doc2", "doc3"]
        self.mock_embedding_generator.embed_documents.return_value = [
            {'text': 'doc1', 'embedding': [0.1, 0.2], 'index': 0},
            {'text': 'doc2', 'embedding': [0.3, 0.4], 'index': 1},
            {'text': 'doc3', 'embedding': [0.5, 0.6], 'index': 2}
        ]
        
        self.retriever.index_documents(documents)
        
        self.assertEqual(self.retriever.documents, documents)
        self.assertEqual(len(self.retriever.embeddings), 3)
        self.mock_embedding_generator.embed_documents.assert_called_once_with(documents)


class TestAnswerGenerator(unittest.TestCase):
    """Test cases for AnswerGenerator class."""
    
    @patch('openai.ChatCompletion.create')
    def test_generate_answer(self, mock_create):
        """Test answer generation."""
        mock_create.return_value = {
            'choices': [{'message': {'content': 'Test answer'}}],
            'usage': {'total_tokens': 100}
        }
        
        generator = AnswerGenerator(api_key="test-key")
        result = generator.generate_answer("test query", "test context")
        
        self.assertEqual(result['answer'], 'Test answer')
        self.assertEqual(result['usage']['total_tokens'], 100)
        mock_create.assert_called_once()
    
    def test_format_user_message(self):
        """Test user message formatting."""
        generator = AnswerGenerator(api_key="test-key")
        message = generator._format_user_message("What is Python?", "Python is a programming language")
        
        self.assertIn("What is Python?", message)
        self.assertIn("Python is a programming language", message)
        self.assertIn("Context:", message)


class TestRAGSystem(unittest.TestCase):
    """Test cases for RAGSystem class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary documents file for testing
        self.test_docs_path = "test_documents.txt"
        with open(self.test_docs_path, 'w', encoding='utf-8') as f:
            f.write("Test document 1\n\nTest document 2\n\nTest document 3")
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.test_docs_path):
            os.remove(self.test_docs_path)
    
    @patch.object(DocumentRetriever, 'index_documents')
    @patch.object(DocumentRetriever, 'load_documents')
    def test_load_documents(self, mock_load, mock_index):
        """Test document loading."""
        mock_load.return_value = ["doc1", "doc2", "doc3"]
        
        rag = RAGSystem(documents_path=self.test_docs_path, api_key="test-key")
        
        mock_load.assert_called_once()
        mock_index.assert_called_once_with(["doc1", "doc2", "doc3"])
    
    def test_get_document_count(self):
        """Test document count retrieval."""
        rag = RAGSystem(documents_path="non_existent_file.txt", api_key="test-key")
        rag.retriever.documents = ["doc1", "doc2", "doc3"]
        
        count = rag.get_document_count()
        self.assertEqual(count, 3)


if __name__ == '__main__':
    # Set environment variable for testing
    os.environ['OPENAI_API_KEY'] = 'test-key'
    
    unittest.main()
