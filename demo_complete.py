#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG System - Complete Demo
===========================
Comprehensive demonstration of the complete RAG pipeline:
Load → Extract → Chunk → Store → Query

This demo shows:
1. Processing a document through the complete pipeline
2. Storing chunks in ChromaDB with embeddings
3. Performing semantic search
4. Retrieving system statistics
5. Exporting results
"""

import logging
import sys
import os
from pathlib import Path
from datetime import datetime

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import Settings, setup_logging
from src.main import RAGSystem
from src.processors.document_processor import DocumentProcessor

# Setup logging
settings = Settings()
setup_logging(settings.log_level)
logger = logging.getLogger("RAG")


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def demo_complete_pipeline():
    """Demonstrate the complete RAG pipeline."""
    
    print_section("RAG SYSTEM - COMPLETE PIPELINE DEMO")
    
    # Print configuration
    print("System Configuration:")
    print(f"  - Embedding Model: {settings.embedding_model_name}")
    print(f"  - Chunk Size: {settings.chunk_size}")
    print(f"  - Chunk Overlap: {settings.chunk_overlap}")
    print(f"  - Storage Path: {settings.chroma_persist_directory}")
    print(f"  - Log Level: {settings.log_level}")
    print()
    
    # Initialize RAG system
    logger.info("Initializing RAG System")
    rag = RAGSystem(settings)
    
    # ========================================================================
    # STEP 1: Process Markdown Document
    # ========================================================================
    print_section("STEP 1: Processing Markdown Document")
    
    markdown_file = "documents/ejemplo.md"
    
    if Path(markdown_file).exists():
        try:
            print(f"Processing: {markdown_file}")
            chunks_stored, stats, report = rag.process_and_store_document(
                markdown_file,
                collection_name="documents",
                save_report=True
            )
            
            print(f"✓ Successfully processed Markdown document")
            print(f"  - Chunks stored: {chunks_stored}")
            print(f"  - Documents loaded: {stats.total_documents}")
            print(f"  - Processing time: {stats.processing_time_seconds:.2f}s")
            print(f"  - Report saved to: {report}")
            print()
            print("Element Distribution:")
            for element_type, count in stats.total_elements.items():
                if count > 0:
                    print(f"  - {element_type}: {count}")
            
        except Exception as e:
            logger.error(f"Error processing Markdown: {e}")
            print(f"✗ Error: {e}")
    else:
        print(f"✗ File not found: {markdown_file}")
    
    print()
    
    # ========================================================================
    # STEP 2: Process PDF Document
    # ========================================================================
    print_section("STEP 2: Processing PDF Document")
    
    pdf_file = "documents/ejemplo.pdf"
    
    if Path(pdf_file).exists():
        try:
            print(f"Processing: {pdf_file}")
            chunks_stored, stats, report = rag.process_and_store_document(
                pdf_file,
                collection_name="documents",
                save_report=True
            )
            
            print(f"✓ Successfully processed PDF document")
            print(f"  - Chunks stored: {chunks_stored}")
            print(f"  - Documents loaded: {stats.total_documents}")
            print(f"  - Processing time: {stats.processing_time_seconds:.2f}s")
            print(f"  - Report saved to: {report}")
            print()
            print("Element Distribution:")
            for element_type, count in stats.total_elements.items():
                if count > 0:
                    print(f"  - {element_type}: {count}")
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            print(f"✗ Error: {e}")
    else:
        print(f"✗ File not found: {pdf_file}")
    
    print()
    
    # ========================================================================
    # STEP 3: Semantic Search
    # ========================================================================
    print_section("STEP 3: Semantic Search")
    
    queries = [
        "Python programming basics",
        "document processing techniques",
        "data extraction methods"
    ]
    
    for query in queries:
        print(f"Query: '{query}'")
        try:
            results = rag.semantic_search(query, top_k=3)
            
            if results:
                print(f"Found {len(results)} results:\n")
                for idx, result in enumerate(results, 1):
                    print(f"  {idx}. Score: {result['similarity_score']:.4f}")
                    print(f"     Source: {result['source']}")
                    print(f"     Type: {result['element_type']}")
                    print()
            else:
                print("No results found")
        
        except Exception as e:
            logger.error(f"Error searching: {e}")
            print(f"✗ Error: {e}")
        
        print()
    
    # ========================================================================
    # STEP 4: System Statistics
    # ========================================================================
    print_section("STEP 4: System Statistics")
    
    try:
        stats = rag.get_statistics()
        
        print("Storage Statistics:")
        print(f"  - Total documents: {stats['storage']['document_count']}")
        print(f"  - Collection: {stats['storage']['collection_name']}")
        print()
        
        if stats['storage'].get('element_type_distribution'):
            print("Element Type Distribution:")
            for elem_type, count in stats['storage']['element_type_distribution'].items():
                print(f"  - {elem_type}: {count}")
        print()
        
        if stats['storage'].get('source_file_distribution'):
            print("Source File Distribution:")
            for source, count in stats['storage']['source_file_distribution'].items():
                print(f"  - {source}: {count}")
        print()
        
        print("Configuration:")
        print(f"  - Chunk size: {stats['configuration']['chunk_size']}")
        print(f"  - Chunk overlap: {stats['configuration']['chunk_overlap']}")
        print(f"  - Embedding model: {stats['configuration']['embedding_model']}")
        print(f"  - Persistence: {stats['configuration']['persistence_path']}")
        print()
        
        if stats['processing_history']['recent_documents']:
            print("Processing History (Recent):")
            for doc in stats['processing_history']['recent_documents'][-3:]:
                print(f"  - {doc.get('file', 'N/A')}")
                print(f"    Chunks: {doc.get('chunks_stored', 0)}")
                print()
    
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        print(f"✗ Error: {e}")
    
    print()
    
    # ========================================================================
    # STEP 5: Export Collection
    # ========================================================================
    print_section("STEP 5: Export Collection")
    
    try:
        export_file = "reports/rag_collection_export.json"
        export_path = rag.export_collection(
            export_file,
            include_embeddings=False
        )
        
        print(f"✓ Collection exported successfully")
        print(f"  - Output file: {export_path}")
        print()
        
        # Show file info
        file_size = Path(export_path).stat().st_size
        print(f"  - File size: {file_size / 1024:.2f} KB")
    
    except Exception as e:
        logger.error(f"Error exporting collection: {e}")
        print(f"✗ Error: {e}")
    
    print()
    
    # ========================================================================
    # STEP 6: System Info
    # ========================================================================
    print_section("STEP 6: System Information")
    
    try:
        info = rag.get_system_info()
        
        print(f"System Name: {info['name']}")
        print(f"Version: {info['version']}")
        print()
        
        print("Configuration Details:")
        for key, value in info['configuration'].items():
            print(f"  - {key}: {value}")
        print()
        
        print(f"Storage Path: {info['storage_path']}")
    
    except Exception as e:
        logger.error(f"Error getting system info: {e}")
        print(f"✗ Error: {e}")
    
    # ========================================================================
    # Final Summary
    # ========================================================================
    print_section("DEMO COMPLETE")
    
    print("Summary:")
    print("  ✓ Document loading (PDF & Markdown)")
    print("  ✓ Element extraction")
    print("  ✓ Recursive text chunking")
    print("  ✓ Vector embedding generation")
    print("  ✓ ChromaDB storage")
    print("  ✓ Semantic search capability")
    print("  ✓ System statistics and reporting")
    print("  ✓ Collection export functionality")
    print()
    print("The RAG system is fully operational and ready for use!")
    print()


if __name__ == "__main__":
    try:
        demo_complete_pipeline()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        print(f"\n✗ Fatal error: {e}")
        sys.exit(1)
