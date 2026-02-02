"""
RAG System - Chunking Module
=============================
Implements text chunking with respect for element boundaries.
"""

from .chunker import RecursiveTextChunker, Chunk, create_chunker

__all__ = [
    'RecursiveTextChunker',
    'Chunk',
    'create_chunker'
]
