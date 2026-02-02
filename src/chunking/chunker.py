"""
RAG System - Recursive Text Chunker Module
==========================================
Implements recursive character-based text splitting with respect for element boundaries.
Ensures that logical units (tables, code blocks, etc.) are kept intact.

Author: RAG System
Version: 1.0.0
"""

import logging
import json
from typing import List, Tuple, Optional
from dataclasses import dataclass, asdict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Configure logger
logger = logging.getLogger("RAG.chunking.chunker")


@dataclass
class Chunk:
    """Represents a chunk of text with metadata."""
    content: str
    chunk_id: str
    source_document: str
    chunk_number: int
    total_chunks: int
    metadata: dict
    element_type: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert chunk to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert chunk to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


class RecursiveTextChunker:
    """
    Implements recursive character-based text splitting.
    
    Features:
    - Respects element boundaries (code blocks, tables, etc.)
    - Configurable chunk size and overlap
    - Preserves metadata through chunks
    - Handles multiple separator levels
    - Logging at each step
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
        respect_element_boundaries: bool = True
    ):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Target size for each chunk
            chunk_overlap: Overlap between consecutive chunks
            separators: List of separators to try (in order)
            respect_element_boundaries: If True, tries to keep logical units together
        """
        if separators is None:
            separators = [
                "\n\n",  # Paragraph breaks
                "\n",    # Line breaks
                ". ",    # Sentence breaks
                " ",     # Word breaks
                ""       # Character breaks (fallback)
            ]
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        self.respect_element_boundaries = respect_element_boundaries
        
        # Initialize LangChain's recursive splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )
        
        logger.info(
            f"RecursiveTextChunker initialized: "
            f"chunk_size={chunk_size}, overlap={chunk_overlap}, "
            f"respect_boundaries={respect_element_boundaries}"
        )
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[dict] = None,
        preserve_code_blocks: bool = True,
        preserve_tables: bool = True
    ) -> List[str]:
        """
        Chunk text using recursive character splitting.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to include
            preserve_code_blocks: If True, tries to keep code blocks intact
            preserve_tables: If True, tries to keep tables intact
        
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            logger.warning("Empty text provided to chunk_text()")
            return []
        
        logger.debug(f"Chunking text of {len(text)} characters")
        
        # Pre-processing: protect special elements if requested
        protected_text = text
        protections = {}
        
        if preserve_code_blocks:
            protected_text, protections = self._protect_code_blocks(protected_text, protections)
        
        if preserve_tables:
            protected_text, protections = self._protect_tables(protected_text, protections)
        
        # Perform chunking using LangChain splitter
        chunks = self.splitter.split_text(protected_text)
        
        # Restore protected elements
        if protections:
            chunks = [self._restore_protected_elements(chunk, protections) for chunk in chunks]
        
        logger.info(f"Text chunked into {len(chunks)} chunks (avg size: {len(text) // max(len(chunks), 1)} chars)")
        
        return chunks
    
    def chunk_documents(
        self,
        documents: List[Document],
        preserve_metadata: bool = True
    ) -> List[Chunk]:
        """
        Chunk LangChain Document objects while preserving metadata.
        
        Args:
            documents: List of LangChain Document objects
            preserve_metadata: If True, preserves and carries metadata through chunks
        
        Returns:
            List of Chunk objects with metadata
        """
        all_chunks = []
        
        logger.info(f"Processing {len(documents)} documents for chunking")
        
        for doc_idx, document in enumerate(documents):
            logger.debug(f"Chunking document {doc_idx + 1}/{len(documents)}")
            
            # Extract metadata
            doc_metadata = document.metadata.copy() if document.metadata else {}
            text = document.page_content
            
            # Chunk the document
            text_chunks = self.chunk_text(text, metadata=doc_metadata)
            
            # Create Chunk objects with metadata
            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunk_id = f"{doc_metadata.get('source', 'unknown')}_{doc_idx}_{chunk_idx}"
                
                # Detect element type if possible
                element_type = self._detect_element_type(chunk_text)
                
                # Create enriched metadata
                chunk_metadata = {
                    **doc_metadata,
                    "chunk_index": chunk_idx,
                    "total_chunks": len(text_chunks),
                    "source_document": f"{doc_metadata.get('source', 'unknown')}",
                    "element_type": element_type,
                    "chunk_size": len(chunk_text)
                }
                
                chunk = Chunk(
                    content=chunk_text,
                    chunk_id=chunk_id,
                    source_document=doc_metadata.get('source', 'unknown'),
                    chunk_number=chunk_idx,
                    total_chunks=len(text_chunks),
                    metadata=chunk_metadata,
                    element_type=element_type
                )
                
                all_chunks.append(chunk)
                logger.debug(f"Created chunk {chunk_id}: {len(chunk_text)} chars, type={element_type}")
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def _protect_code_blocks(self, text: str, protections: dict) -> Tuple[str, dict]:
        """
        Protect code blocks from being split.
        Replaces them with placeholders during chunking.
        
        Args:
            text: Original text
            protections: Dictionary of protections
        
        Returns:
            Tuple of (protected_text, updated_protections)
        """
        import re
        
        # Pattern for markdown code blocks
        pattern = r'```[\s\S]*?```'
        code_blocks = re.findall(pattern, text)
        
        for idx, block in enumerate(code_blocks):
            placeholder = f"<<<CODE_BLOCK_{idx}>>>"
            text = text.replace(block, placeholder, 1)
            protections[placeholder] = block
        
        if code_blocks:
            logger.debug(f"Protected {len(code_blocks)} code blocks")
        
        return text, protections
    
    def _protect_tables(self, text: str, protections: dict) -> Tuple[str, dict]:
        """
        Protect tables from being split.
        Replaces them with placeholders during chunking.
        
        Args:
            text: Original text
            protections: Dictionary of protections
        
        Returns:
            Tuple of (protected_text, updated_protections)
        """
        import re
        
        # Pattern for markdown tables (lines with pipes)
        lines = text.split('\n')
        protected_lines = []
        current_table = []
        is_in_table = False
        table_idx = 0
        
        for line in lines:
            if '|' in line and line.strip():
                if not is_in_table:
                    is_in_table = True
                    current_table = [line]
                else:
                    current_table.append(line)
            else:
                if is_in_table and current_table:
                    # End of table
                    table_text = '\n'.join(current_table)
                    placeholder = f"<<<TABLE_{table_idx}>>>"
                    protections[placeholder] = table_text
                    protected_lines.append(placeholder)
                    table_idx += 1
                    current_table = []
                    is_in_table = False
                
                protected_lines.append(line)
        
        # Handle table at end of text
        if current_table:
            table_text = '\n'.join(current_table)
            placeholder = f"<<<TABLE_{table_idx}>>>"
            protections[placeholder] = table_text
            protected_lines.append(placeholder)
        
        if table_idx > 0:
            logger.debug(f"Protected {table_idx} tables")
        
        return '\n'.join(protected_lines), protections
    
    def _restore_protected_elements(self, text: str, protections: dict) -> str:
        """
        Restore protected elements (code blocks, tables) back into the text.
        
        Args:
            text: Text with placeholders
            protections: Dictionary of protections
        
        Returns:
            Text with protected elements restored
        """
        for placeholder, original in protections.items():
            text = text.replace(placeholder, original)
        
        return text
    
    def _detect_element_type(self, text: str) -> Optional[str]:
        """
        Detect the type of element in the chunk.
        
        Args:
            text: Chunk text
        
        Returns:
            Element type string or None
        """
        # Code block detection
        if "```" in text or text.strip().startswith(('def ', 'class ', 'import ', 'from ')):
            return "code_block"
        
        # Table detection
        if '|' in text and text.count('|') > 4:
            return "table"
        
        # List detection
        if text.strip().startswith(('- ', '* ', '+ ')) or text.strip().startswith(('1. ', '2. ', '3. ')):
            return "list"
        
        # Heading detection
        if text.strip().startswith('#'):
            return "heading"
        
        # Quote detection
        if text.strip().startswith(('> ', '> ')) or text.strip().startswith('"'):
            return "quote"
        
        return "paragraph"
    
    def get_statistics(self, chunks: List[Chunk]) -> dict:
        """
        Generate statistics about the chunks.
        
        Args:
            chunks: List of Chunk objects
        
        Returns:
            Dictionary with statistics
        """
        if not chunks:
            return {
                "total_chunks": 0,
                "average_size": 0,
                "min_size": 0,
                "max_size": 0,
                "element_distribution": {}
            }
        
        sizes = [len(chunk.content) for chunk in chunks]
        element_types = {}
        
        for chunk in chunks:
            elem_type = chunk.element_type or "unknown"
            element_types[elem_type] = element_types.get(elem_type, 0) + 1
        
        stats = {
            "total_chunks": len(chunks),
            "average_size": sum(sizes) // len(sizes),
            "min_size": min(sizes),
            "max_size": max(sizes),
            "total_content_size": sum(sizes),
            "element_distribution": element_types
        }
        
        logger.info(f"Chunk statistics: {stats}")
        return stats
    
    def save_chunks_to_json(self, chunks: List[Chunk], filepath: str) -> None:
        """
        Save chunks to a JSON file.
        
        Args:
            chunks: List of Chunk objects
            filepath: Path to save JSON file
        """
        try:
            data = {
                "metadata": {
                    "total_chunks": len(chunks),
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap
                },
                "chunks": [chunk.to_dict() for chunk in chunks]
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"Chunks saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving chunks to JSON: {e}")
            raise


def create_chunker(
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    respect_element_boundaries: bool = True
) -> RecursiveTextChunker:
    """
    Factory function to create a chunker instance.
    
    Args:
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        respect_element_boundaries: Whether to protect logical units
    
    Returns:
        Configured RecursiveTextChunker instance
    """
    return RecursiveTextChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        respect_element_boundaries=respect_element_boundaries
    )
