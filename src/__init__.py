"""
RAG System - Retrieval-Augmented Generation
Main package for document loading, processing, storage, and retrieval.

Complete pipeline:
1. Load documents (PDF, Markdown)
2. Extract elements (headings, code, tables, etc.)
3. Chunk content recursively
4. Store in vector database (ChromaDB)
5. Perform semantic search and retrieval
"""

# Configuration
from src.config import settings, logger, setup_logging

# Document Loading
from src.loaders import PDFLoader, MarkdownLoader

# Parsing and Element Extraction
from src.parsers import ElementExtractor

# Document Processing
from src.processors import DocumentProcessor, ProcessingStatistics

# Text Chunking
from src.chunking import RecursiveTextChunker, Chunk, create_chunker

# Vector Storage
from src.storage import ChromaDBStore

# Main API
from src.main import RAGSystem

__version__ = "1.0.0"

__all__ = [
    # Configuration
    "settings",
    "logger",
    "setup_logging",
    # Loaders
    "PDFLoader",
    "MarkdownLoader",
    # Parsing
    "ElementExtractor",
    # Processing
    "DocumentProcessor",
    "ProcessingStatistics",
    # Chunking
    "RecursiveTextChunker",
    "Chunk",
    "create_chunker",
    # Storage
    "ChromaDBStore",
    # Main API
    "RAGSystem"
]
