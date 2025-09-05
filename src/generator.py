"""
Answer generation module for RAG system.
Handles response generation using OpenAI's chat API.
"""

import os
from typing import List, Dict, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class AnswerGenerator:
    """Generates answers using OpenAI's chat API with retrieved context."""
    
    def __init__(self, model: str = None, api_key: str = None):
        """
        Initialize the answer generator.
        
        Args:
            model: OpenAI chat model to use
            api_key: OpenAI API key
        """
        self.model = model or os.getenv("CHAT_MODEL", "gpt-3.5-turbo")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.max_tokens = int(os.getenv("MAX_TOKENS", 1000))
        self.temperature = float(os.getenv("TEMPERATURE", 0.7))
        
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.api_key)
    
    def generate_answer(self, query: str, context: str, 
                       system_prompt: str = None) -> Dict[str, Any]:
        """
        Generate an answer based on query and retrieved context.
        
        Args:
            query: User's question
            context: Retrieved context from documents
            system_prompt: Optional custom system prompt
            
        Returns:
            Dictionary with 'answer', 'model', and 'usage' keys
        """
        if not system_prompt:
            system_prompt = self._get_default_system_prompt()
        
        # Create the user message with context and query
        user_message = self._format_user_message(query, context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            return {
                'answer': response.choices[0].message.content.strip(),
                'model': self.model,
                'usage': response.usage.model_dump() if response.usage else {}
            }
        except Exception as e:
            raise Exception(f"Error generating answer: {str(e)}")
    
    def _get_default_system_prompt(self) -> str:
        """
        Get the default system prompt for the RAG system.
        
        Returns:
            Default system prompt string
        """
        return """You are a helpful AI assistant that answers questions based on provided context documents.

Instructions:
1. Use only the information provided in the context documents to answer questions
2. If the context doesn't contain enough information to answer the question, say so clearly
3. Be concise and accurate in your responses
4. If you're unsure about something, express that uncertainty
5. Don't make up information that isn't in the provided context

Your goal is to provide helpful, accurate answers based solely on the given context."""
    
    def _format_user_message(self, query: str, context: str) -> str:
        """
        Format the user message with context and query.
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted message string
        """
        return f"""Context:
{context}

Question: {query}

Please answer the question based on the provided context."""
    
    def generate_with_sources(self, query: str, retrieved_docs: List[Dict[str, Any]], 
                            system_prompt: str = None) -> Dict[str, Any]:
        """
        Generate answer with source information.
        
        Args:
            query: User's question
            retrieved_docs: List of retrieved documents with scores
            system_prompt: Optional custom system prompt
            
        Returns:
            Dictionary with 'answer', 'sources', 'model', and 'usage' keys
        """
        # Create context from retrieved documents
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(f"Source {i}:\n{doc['text']}")
            sources.append({
                'index': doc['index'],
                'score': doc['score'],
                'text_preview': doc['text'][:100] + "..." if len(doc['text']) > 100 else doc['text']
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate answer
        result = self.generate_answer(query, context, system_prompt)
        
        # Add source information
        result['sources'] = sources
        
        return result
