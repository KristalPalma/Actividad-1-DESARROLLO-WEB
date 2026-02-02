"""
RAG System - Document Processor Module
=======================================
Orchestrates the complete document processing pipeline.
Handles auto-detection of file type, extraction, chunking, and storage.

Author: RAG System
Version: 1.0.0
"""

import logging
import json
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

from langchain_core.documents import Document

from ..loaders.pdf_loader import PDFLoader
from ..loaders.markdown_loader import MarkdownLoader
from ..parsers.element_extractor import ElementExtractor
from ..chunking.chunker import RecursiveTextChunker, Chunk

# Configure logger
logger = logging.getLogger("RAG.processors.document_processor")


@dataclass
class ProcessingStatistics:
    """Statistics about document processing."""
    file_path: str
    file_type: str
    processing_start: str
    processing_end: str
    total_documents: int
    total_chunks: int
    total_elements: dict
    average_chunk_size: int
    processing_time_seconds: float
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


class DocumentProcessor:
    """
    Orchestrates complete document processing pipeline.
    
    Pipeline:
    1. Auto-detect file type (PDF or Markdown)
    2. Load document using appropriate loader
    3. Extract elements (headings, code blocks, etc.)
    4. Chunk content recursively
    5. Preserve metadata throughout the pipeline
    6. Generate statistics
    """
    
    SUPPORTED_FORMATS = {
        '.pdf': 'pdf',
        '.md': 'markdown',
        '.markdown': 'markdown'
    }
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        respect_element_boundaries: bool = True
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target size for chunks
            chunk_overlap: Overlap between consecutive chunks
            respect_element_boundaries: Whether to protect logical units
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_element_boundaries = respect_element_boundaries
        
        # Initialize components
        self.pdf_loader = PDFLoader()
        self.markdown_loader = MarkdownLoader()
        self.element_extractor = ElementExtractor()
        self.chunker = RecursiveTextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            respect_element_boundaries=respect_element_boundaries
        )
        
        logger.info("DocumentProcessor initialized")
    
    def detect_file_type(self, file_path: str) -> Optional[str]:
        """
        Auto-detect file type from extension.
        
        Args:
            file_path: Path to the file
        
        Returns:
            File type string ('pdf', 'markdown') or None if not supported
        """
        path = Path(file_path)
        extension = path.suffix.lower()
        
        if extension not in self.SUPPORTED_FORMATS:
            logger.error(f"Unsupported file format: {extension}")
            return None
        
        file_type = self.SUPPORTED_FORMATS[extension]
        logger.info(f"Detected file type: {file_type} for {file_path}")
        return file_type
    
    def process_document(self, file_path: str) -> Tuple[List[Chunk], ProcessingStatistics, dict]:
        """
        Process a document through the complete pipeline.
        
        Pipeline:
        1. Auto-detect file type
        2. Load document
        3. Extract elements
        4. Chunk content
        5. Generate statistics
        
        Args:
            file_path: Path to document to process
        
        Returns:
            Tuple of (chunks, statistics, metadata)
        """
        start_time = datetime.now()
        start_str = start_time.isoformat()
        
        logger.info(f"Starting document processing: {file_path}")
        
        try:
            # Step 1: Detect file type
            file_type = self.detect_file_type(file_path)
            if not file_type:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            # Step 2: Load document
            logger.info(f"Loading document as {file_type}")
            if file_type == 'pdf':
                documents = self.pdf_loader.load(file_path)
            else:  # markdown
                documents = self.markdown_loader.load(file_path)
            
            if not documents:
                raise ValueError(f"No documents loaded from {file_path}")
            
            logger.info(f"Loaded {len(documents)} document objects")
            
            # Step 3: Extract elements
            logger.info("Extracting elements from documents")
            element_stats = self._extract_elements_from_documents(documents)
            
            # Step 4: Chunk content
            logger.info("Chunking documents")
            chunks = self.chunker.chunk_documents(documents)
            
            if not chunks:
                logger.warning("No chunks generated from documents")
            
            logger.info(f"Generated {len(chunks)} chunks")
            
            # Step 5: Collect metadata
            all_metadata = self._collect_metadata(file_path, documents)
            
            # Step 6: Generate statistics
            end_time = datetime.now()
            end_str = end_time.isoformat()
            processing_time = (end_time - start_time).total_seconds()
            
            statistics = ProcessingStatistics(
                file_path=str(file_path),
                file_type=file_type,
                processing_start=start_str,
                processing_end=end_str,
                total_documents=len(documents),
                total_chunks=len(chunks),
                total_elements=element_stats,
                average_chunk_size=sum(len(c.content) for c in chunks) // max(len(chunks), 1),
                processing_time_seconds=processing_time
            )
            
            logger.info(f"Document processing complete in {processing_time:.2f} seconds")
            logger.info(f"Statistics: {len(documents)} docs, {len(chunks)} chunks, "
                       f"{element_stats} elements")
            
            return chunks, statistics, all_metadata
        
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {e}", exc_info=True)
            raise
    
    def process_batch(self, file_paths: List[str]) -> Tuple[List[Chunk], List[ProcessingStatistics]]:
        """
        Process multiple documents.
        
        Args:
            file_paths: List of file paths to process
        
        Returns:
            Tuple of (all_chunks, all_statistics)
        """
        all_chunks = []
        all_statistics = []
        
        logger.info(f"Starting batch processing of {len(file_paths)} documents")
        
        for idx, file_path in enumerate(file_paths, 1):
            try:
                logger.info(f"Processing batch item {idx}/{len(file_paths)}: {file_path}")
                chunks, stats, _ = self.process_document(file_path)
                all_chunks.extend(chunks)
                all_statistics.append(stats)
            except Exception as e:
                logger.error(f"Skipping {file_path} due to error: {e}")
                continue
        
        logger.info(f"Batch processing complete: {len(all_chunks)} total chunks from "
                   f"{len(all_statistics)} successful documents")
        
        return all_chunks, all_statistics
    
    def _extract_elements_from_documents(self, documents: List[Document]) -> dict:
        """
        Extract elements from documents and collect statistics.
        
        Args:
            documents: List of Document objects
        
        Returns:
            Dictionary with element statistics
        """
        element_stats = {
            'headings': 0,
            'paragraphs': 0,
            'lists': 0,
            'tables': 0,
            'code_blocks': 0,
            'images': 0,
            'links': 0,
            'quotes': 0
        }
        
        for idx, doc in enumerate(documents):
            try:
                elements = self.element_extractor.extract_all_elements(doc.page_content)
                
                element_stats['headings'] += len(elements.get('headings', []))
                element_stats['paragraphs'] += len(elements.get('paragraphs', []))
                element_stats['lists'] += len(elements.get('lists', []))
                element_stats['tables'] += len(elements.get('tables', []))
                element_stats['code_blocks'] += len(elements.get('code_blocks', []))
                element_stats['images'] += len(elements.get('images', []))
                element_stats['links'] += len(elements.get('links', []))
                element_stats['quotes'] += len(elements.get('quotes', []))
                
                logger.debug(f"Document {idx}: extracted {sum(len(v) for v in elements.values() if isinstance(v, list))} elements")
            except Exception as e:
                logger.warning(f"Error extracting elements from document {idx}: {e}")
        
        return element_stats
    
    def _collect_metadata(self, file_path: str, documents: List[Document]) -> dict:
        """
        Collect metadata from documents.
        
        Args:
            file_path: Original file path
            documents: List of Document objects
        
        Returns:
            Dictionary with collected metadata
        """
        metadata = {
            "source_file": str(file_path),
            "processing_timestamp": datetime.now().isoformat(),
            "document_count": len(documents),
            "documents_metadata": []
        }
        
        for doc_idx, doc in enumerate(documents):
            doc_meta = {
                "index": doc_idx,
                "metadata": doc.metadata if doc.metadata else {},
                "content_size": len(doc.page_content)
            }
            metadata["documents_metadata"].append(doc_meta)
        
        return metadata
    
    def save_processing_report(
        self,
        chunks: List[Chunk],
        statistics: ProcessingStatistics,
        output_dir: str = "./reports"
    ) -> str:
        """
        Save a detailed processing report.
        
        Args:
            chunks: List of chunks
            statistics: Processing statistics
            output_dir: Directory to save report
        
        Returns:
            Path to saved report file
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Generate report filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_stem = Path(statistics.file_path).stem
            report_file = output_path / f"processing_report_{file_stem}_{timestamp}.json"
            
            # Prepare report data
            report = {
                "statistics": statistics.to_dict(),
                "chunk_statistics": {
                    "total_chunks": len(chunks),
                    "average_size": sum(len(c.content) for c in chunks) // max(len(chunks), 1),
                    "min_size": min((len(c.content) for c in chunks), default=0),
                    "max_size": max((len(c.content) for c in chunks), default=0),
                    "element_distribution": {}
                },
                "chunks_summary": []
            }
            
            # Collect element distribution
            for chunk in chunks:
                elem_type = chunk.element_type or "unknown"
                report["chunk_statistics"]["element_distribution"][elem_type] = \
                    report["chunk_statistics"]["element_distribution"].get(elem_type, 0) + 1
                
                # Add chunk summary (first 100 chars)
                report["chunks_summary"].append({
                    "chunk_id": chunk.chunk_id,
                    "preview": chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content,
                    "size": len(chunk.content),
                    "type": chunk.element_type
                })
            
            # Save report
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"Processing report saved to {report_file}")
            return str(report_file)
        
        except Exception as e:
            logger.error(f"Error saving processing report: {e}")
            raise
    
    def get_processing_summary(
        self,
        chunks: List[Chunk],
        statistics: ProcessingStatistics
    ) -> str:
        """
        Generate a human-readable processing summary.
        
        Args:
            chunks: List of chunks
            statistics: Processing statistics
        
        Returns:
            Formatted summary string
        """
        summary = f"""
{'='*70}
DOCUMENT PROCESSING SUMMARY
{'='*70}

File Information:
  - Source: {statistics.file_path}
  - Type: {statistics.file_type.upper()}
  - Processing Time: {statistics.processing_time_seconds:.2f}s

Processing Results:
  - Documents Loaded: {statistics.total_documents}
  - Chunks Generated: {statistics.total_chunks}
  - Average Chunk Size: {statistics.average_chunk_size} characters

Element Distribution:
  - Headings: {statistics.total_elements.get('headings', 0)}
  - Paragraphs: {statistics.total_elements.get('paragraphs', 0)}
  - Lists: {statistics.total_elements.get('lists', 0)}
  - Code Blocks: {statistics.total_elements.get('code_blocks', 0)}
  - Links: {statistics.total_elements.get('links', 0)}
  - Tables: {statistics.total_elements.get('tables', 0)}
  - Images: {statistics.total_elements.get('images', 0)}
  - Quotes: {statistics.total_elements.get('quotes', 0)}

Chunk Distribution by Type:
"""
        
        # Calculate chunk type distribution
        type_dist = {}
        for chunk in chunks:
            elem_type = chunk.element_type or "unknown"
            type_dist[elem_type] = type_dist.get(elem_type, 0) + 1
        
        for elem_type, count in sorted(type_dist.items()):
            summary += f"  - {elem_type.replace('_', ' ').title()}: {count}\n"
        
        summary += f"{'='*70}\n"
        return summary
