"""
RAG System - Main API Module
==============================
High-level API for the complete RAG system.
Provides main entry points for document processing, querying, and management.

Author: RAG System
Version: 1.0.0
"""

import logging
import sys
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from datetime import datetime

from .config.settings import Settings
from .processors.document_processor import DocumentProcessor, ProcessingStatistics
from .chunking.chunker import Chunk
from .storage.chroma_store import ChromaDBStore

# Configure logger
logger = logging.getLogger("RAG")


class RAGSystem:
    """
    High-level API for the Retrieval-Augmented Generation (RAG) system.
    
    Provides:
    - Document processing and chunking
    - Vector storage and management
    - Semantic search
    - Date-based filtering
    - Statistics and reporting
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize the RAG system.
        
        Args:
            settings: Optional Settings object (loads from .env if not provided)
        """
        self.settings = settings or Settings()
        
        # Initialize components
        logger.info("Initializing RAG System")
        
        self.processor = DocumentProcessor(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            respect_element_boundaries=True
        )
        
        self.store = ChromaDBStore(
            persist_directory=self.settings.chroma_persist_directory,
            embedding_model=self.settings.embedding_model_name,
            collection_name="documents"
        )
        
        self.processing_history = []
        
        logger.info("RAG System initialized successfully")
    
    def process_and_store_document(
        self,
        file_path: str,
        collection_name: str = "documents",
        save_report: bool = True
    ) -> Tuple[int, ProcessingStatistics, str]:
        """
        Process a document and store chunks in the vector database.
        
        Pipeline:
        1. Load document
        2. Extract elements
        3. Chunk content
        4. Generate embeddings
        5. Store in ChromaDB
        6. Generate report
        
        Args:
            file_path: Path to document
            collection_name: ChromaDB collection name
            save_report: Whether to save processing report
        
        Returns:
            Tuple of (chunks_stored, statistics, report_path)
        """
        logger.info(f"Starting: process_and_store_document('{file_path}')")
        
        try:
            # Step 1-4: Process document
            chunks, statistics, metadata = self.processor.process_document(file_path)
            
            # Step 5: Store chunks
            chunk_ids = self.store.add_chunks(
                chunks,
                collection_name=collection_name,
                use_temporal_prefix=True
            )
            
            # Step 6: Generate report
            report_path = ""
            if save_report:
                report_path = self.processor.save_processing_report(chunks, statistics)
                logger.info(f"Report saved to {report_path}")
            
            # Store in history
            self.processing_history.append({
                "file": file_path,
                "timestamp": datetime.now().isoformat(),
                "chunks_stored": len(chunk_ids),
                "statistics": statistics.to_dict()
            })
            
            logger.info(f"Successfully processed and stored {len(chunk_ids)} chunks from {file_path}")
            
            return len(chunk_ids), statistics, report_path
        
        except Exception as e:
            logger.error(f"Error processing document: {e}", exc_info=True)
            raise
    
    def process_batch_and_store(
        self,
        file_paths: List[str],
        collection_name: str = "documents"
    ) -> Tuple[int, List[ProcessingStatistics]]:
        """
        Process multiple documents and store them.
        
        Args:
            file_paths: List of document paths
            collection_name: ChromaDB collection name
        
        Returns:
            Tuple of (total_chunks_stored, list_of_statistics)
        """
        logger.info(f"Starting batch processing of {len(file_paths)} documents")
        
        total_chunks_stored = 0
        all_statistics = []
        
        for idx, file_path in enumerate(file_paths, 1):
            try:
                logger.info(f"Processing batch item {idx}/{len(file_paths)}: {file_path}")
                chunks_stored, stats, _ = self.process_and_store_document(
                    file_path,
                    collection_name=collection_name,
                    save_report=False
                )
                total_chunks_stored += chunks_stored
                all_statistics.append(stats)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue
        
        logger.info(f"Batch processing complete: {total_chunks_stored} total chunks stored")
        return total_chunks_stored, all_statistics
    
    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        collection_name: str = "documents"
    ) -> List[Dict]:
        """
        Perform semantic search on stored documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            collection_name: ChromaDB collection name
        
        Returns:
            List of search results with metadata
        """
        logger.info(f"Performing semantic search: '{query}' (top {top_k})")
        
        try:
            results = self.store.search_by_similarity(query, top_k=top_k)
            
            formatted_results = []
            for chunk_id, score, metadata in results:
                result = {
                    "chunk_id": chunk_id,
                    "similarity_score": float(score),
                    "source": metadata.get('source', 'unknown'),
                    "element_type": metadata.get('element_type', 'unknown'),
                    "chunk_number": metadata.get('chunk_index', 0),
                    "metadata": metadata
                }
                formatted_results.append(result)
                logger.debug(f"Result: {chunk_id} (score: {score:.4f})")
            
            return formatted_results
        
        except Exception as e:
            logger.error(f"Error in semantic search: {e}", exc_info=True)
            raise
    
    def search_by_date_range(
        self,
        start_date: str,
        end_date: str,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Search for documents within a date range.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            top_k: Maximum results
        
        Returns:
            List of search results
        """
        logger.info(f"Searching date range: {start_date} to {end_date}")
        
        try:
            results = self.store.search_by_date_range(start_date, end_date, top_k=top_k)
            
            formatted_results = []
            for chunk_id, metadata in results:
                result = {
                    "chunk_id": chunk_id,
                    "source": metadata.get('source', 'unknown'),
                    "file_created": metadata.get('file_created', 'unknown'),
                    "metadata": metadata
                }
                formatted_results.append(result)
            
            logger.info(f"Found {len(formatted_results)} results in date range")
            return formatted_results
        
        except Exception as e:
            logger.error(f"Error searching by date: {e}", exc_info=True)
            return []
    
    def get_statistics(self, collection_name: str = "documents") -> Dict:
        """
        Get comprehensive statistics about the system.
        
        Args:
            collection_name: ChromaDB collection name
        
        Returns:
            Dictionary with statistics
        """
        logger.info("Retrieving system statistics")
        
        try:
            store_stats = self.store.get_collection_stats(collection_name)
            
            stats = {
                "system_timestamp": datetime.now().isoformat(),
                "storage": store_stats,
                "processing_history": {
                    "total_documents_processed": len(self.processing_history),
                    "recent_documents": self.processing_history[-5:] if self.processing_history else []
                },
                "configuration": {
                    "chunk_size": self.settings.chunk_size,
                    "chunk_overlap": self.settings.chunk_overlap,
                    "embedding_model": self.settings.embedding_model_name,
                    "persistence_path": self.settings.chroma_persist_directory
                }
            }
            
            return stats
        
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            raise
    
    def delete_documents_by_date(self, start_date: str, end_date: str) -> int:
        """
        Delete documents within a date range.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        
        Returns:
            Number of documents deleted
        """
        logger.warning(f"Deleting documents between {start_date} and {end_date}")
        
        return self.store.delete_by_date_range(start_date, end_date)
    
    def export_collection(
        self,
        output_file: str,
        collection_name: str = "documents",
        include_embeddings: bool = False
    ) -> str:
        """
        Export collection to JSON file.
        
        Args:
            output_file: Output file path
            collection_name: Collection to export
            include_embeddings: Whether to include embeddings
        
        Returns:
            Path to exported file
        """
        logger.info(f"Exporting collection to {output_file}")
        
        return self.store.export_collection_to_json(
            output_file,
            collection_name=collection_name,
            include_embeddings=include_embeddings
        )
    
    def get_system_info(self) -> Dict:
        """
        Get system information and configuration.
        
        Returns:
            Dictionary with system information
        """
        return {
            "name": "RAG System",
            "version": "1.0.0",
            "initialized": datetime.now().isoformat(),
            "configuration": {
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "embedding_model": self.settings.embedding_model_name,
                "log_level": self.settings.log_level,
                "storage_path": self.settings.chroma_persist_directory,
                "pdf_max_pages": self.settings.pdf_max_pages or "unlimited"
            },
            "storage_path": str(Path(self.settings.chroma_persist_directory).absolute())
        }


# CLI Interface
def main():
    """Command-line interface for RAG system."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="RAG System - Retrieval-Augmented Generation"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # process command
    process_parser = subparsers.add_parser('process', help='Process and store documents')
    process_parser.add_argument('files', nargs='+', help='Files to process')
    process_parser.add_argument('-c', '--collection', default='documents', help='Collection name')
    process_parser.add_argument('--no-report', action='store_true', help='Skip report generation')
    
    # search command
    search_parser = subparsers.add_parser('search', help='Semantic search')
    search_parser.add_argument('query', help='Search query')
    search_parser.add_argument('-k', '--top-k', type=int, default=5, help='Number of results')
    
    # stats command
    stats_parser = subparsers.add_parser('stats', help='Get system statistics')
    
    # export command
    export_parser = subparsers.add_parser('export', help='Export collection')
    export_parser.add_argument('output', help='Output file path')
    export_parser.add_argument('--include-embeddings', action='store_true')
    
    # info command
    info_parser = subparsers.add_parser('info', help='Get system info')
    
    args = parser.parse_args()
    
    # Initialize system
    rag = RAGSystem()
    
    try:
        if args.command == 'process':
            for file_path in args.files:
                chunks_stored, stats, report = rag.process_and_store_document(
                    file_path,
                    collection_name=args.collection,
                    save_report=not args.no_report
                )
                print(f"✓ Processed {file_path}: {chunks_stored} chunks stored")
                print(rag.processor.get_processing_summary([], stats))
        
        elif args.command == 'search':
            results = rag.semantic_search(args.query, top_k=args.top_k)
            print(f"\nSearch Results for: '{args.query}'\n")
            for idx, result in enumerate(results, 1):
                print(f"{idx}. Source: {result['source']}")
                print(f"   Score: {result['similarity_score']:.4f}")
                print(f"   Type: {result['element_type']}\n")
        
        elif args.command == 'stats':
            stats = rag.get_statistics()
            print(f"\nSystem Statistics:\n")
            print(f"Documents stored: {stats['storage'].get('document_count', 0)}")
            print(f"Collections: {stats['storage'].get('collection_name', 'N/A')}")
            print(f"Processing history: {len(stats['processing_history']['recent_documents'])} recent items")
        
        elif args.command == 'export':
            output_path = rag.export_collection(
                args.output,
                include_embeddings=args.include_embeddings
            )
            print(f"✓ Collection exported to {output_path}")
        
        elif args.command == 'info':
            info = rag.get_system_info()
            print(f"\nRAG System Information:\n")
            for key, value in info.items():
                if isinstance(value, dict):
                    print(f"{key}:")
                    for k, v in value.items():
                        print(f"  {k}: {v}")
                else:
                    print(f"{key}: {value}")
        
        else:
            parser.print_help()
    
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
