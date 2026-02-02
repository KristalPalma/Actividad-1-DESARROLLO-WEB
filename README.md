# 🎯 RAG System - Complete Implementation

> **Production-Ready Retrieval-Augmented Generation System**  
> Version: 1.0.0 | Status: ✅ COMPLETE

## 📋 Overview

Comprehensive document processing and semantic search system with:
- ✅ Multi-format document loading (PDF, Markdown)
- ✅ Advanced element extraction (8 types)
- ✅ Recursive text chunking with element protection
- ✅ Vector storage with ChromaDB
- ✅ Semantic search capabilities
- ✅ CLI interface with 5 commands
- ✅ Comprehensive logging and metadata

## 🚀 Quick Start

### 1. Setup

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Copy configuration
Copy-Item .env.example .env
```

### 2. Run Demo

```powershell
# Full pipeline demo (processes PDF + Markdown, searches, exports)
python demo_complete.py

# Basic Phase 1 demo
python demo.py
```

### 3. Use CLI

```powershell
# Process documents
python -m src.main process documents/*.pdf -c my_collection

# Semantic search
python -m src.main search "machine learning" -k 5

# Get statistics
python -m src.main stats

# Export collection
python -m src.main export backup.json --include-embeddings

# System info
python -m src.main info
```

## 📁 Project Structure

```
RAG/
├── src/
│   ├── config/
│   │   ├── settings.py           Configuration & logging (150 lines)
│   │   └── __init__.py
│   ├── loaders/
│   │   ├── pdf_loader.py         PDF processing (371 lines)
│   │   ├── markdown_loader.py    Markdown processing (450 lines)
│   │   └── __init__.py
│   ├── parsers/
│   │   ├── element_extractor.py  8-type element extraction (480 lines)
│   │   └── __init__.py
│   ├── chunking/
│   │   ├── chunker.py            Recursive text splitting (310 lines)
│   │   └── __init__.py
│   ├── processors/
│   │   ├── document_processor.py  Pipeline orchestration (420 lines)
│   │   └── __init__.py
│   ├── storage/
│   │   ├── chroma_store.py       Vector storage (350 lines)
│   │   └── __init__.py
│   ├── main.py                   High-level API (435 lines)
│   └── __init__.py
├── documents/                    Sample documents
├── logs/                         System logs (auto-generated)
├── metadata/                     Extracted metadata (auto-generated)
├── reports/                      Processing reports (auto-generated)
├── chroma_db/                    Vector storage (auto-generated)
├── demo.py                       Basic demo
├── demo_complete.py              Full pipeline demo
├── requirements.txt              Dependencies
├── .env                          Configuration
└── README.md                     This file
```

## 💻 CLI Commands

### Process Documents
```powershell
# Single file
python -m src.main process documents/file.pdf

# Multiple files
python -m src.main process documents/*.pdf -c my_collection

# Without reports
python -m src.main process documents/file.pdf --no-report
```

### Search
```powershell
# Basic search
python -m src.main search "query text"

# Top 10 results
python -m src.main search "machine learning" -k 10

# Date range search
python -m src.main search "query" --from 2026-01-01 --to 2026-02-28
```

### Statistics
```powershell
# View all statistics
python -m src.main stats

# Collection info
python -m src.main info
```

### Export
```powershell
# Export collection
python -m src.main export backup.json

# With embeddings
python -m src.main export backup.json --include-embeddings
```

## 🔧 Configuration (.env)

```env
# Embeddings
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# ChromaDB
CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION_NAME=documents
CHROMA_PERSIST_DIRECTORY=./chroma_db

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Document Processing
PDF_MAX_PAGES=None
PDF_EXTRACT_IMAGES=true

# Logging
LOG_LEVEL=DEBUG
LOG_FILE_PATH=./logs
LOG_FILE_NAME=rag_system.log

# Paths
DOCUMENT_SOURCE_PATH=./documents
METADATA_JSON_PATH=./metadata
REPORTS_PATH=./reports
```

## 🐍 Python API

### Basic Usage

```python
from src.main import RAGSystem

# Initialize
rag = RAGSystem()

# Process and store
chunks, stats, report_path = rag.process_and_store_document("file.pdf")

# Search
results = rag.semantic_search("query", top_k=5)
for chunk_id, score, metadata in results:
    print(f"Score: {score:.3f} - {metadata}")

# Statistics
stats = rag.get_statistics()
print(stats)
```

### Batch Processing

```python
from src.main import RAGSystem
from pathlib import Path

rag = RAGSystem()

# Process multiple documents
pdf_files = list(Path("documents").glob("*.pdf"))
total_chunks, stats_list = rag.process_batch_and_store(pdf_files)

print(f"Processed {len(stats_list)} documents")
print(f"Total chunks: {total_chunks}")
```

### Date Range Search

```python
from datetime import datetime
from src.main import RAGSystem

rag = RAGSystem()

# Search by date
results = rag.search_by_date_range(
    start_date=datetime(2026, 1, 1),
    end_date=datetime(2026, 2, 1)
)

# Delete by date
deleted_count = rag.delete_documents_by_date(
    start_date=datetime(2026, 1, 1)
)
```

## 📊 Processing Pipeline

```
Input File
    ↓
[Phase 1] Load & Extract
    ├── PDF/Markdown detection
    ├── Content extraction
    └── Element identification (8 types)
    ↓
[Phase 2] Chunk
    ├── Recursive text splitting
    ├── Code/table protection
    └── Element type detection
    ↓
[Phase 3] Process
    ├── Batch handling
    ├── Statistics collection
    └── Report generation
    ↓
[Phase 4] Embed
    ├── SentenceTransformer (384-dim)
    └── ChromaDB storage
    ↓
[Phase 5] Search
    ├── Semantic similarity
    ├── Date filtering
    ├── Metadata filtering
    └── Collection export
```

### Supported Element Types
- Headings (H1-H6)
- Paragraphs
- Lists (ordered, unordered)
- Tables
- Code blocks
- Images
- Links
- Quotes

### Supported Formats
- **.pdf** - PDF documents (PyMuPDF)
- **.md, .markdown** - Markdown with YAML frontmatter

### Search Capabilities
- **Semantic** - Vector similarity search
- **Temporal** - Date range filtering
- **Metadata** - Custom field filtering
- **Export** - JSON backup with optional embeddings

## 📝 Logging

```powershell
# View logs
Get-Content logs/rag_system.log -Tail 100

# Enable debug
# Set LOG_LEVEL=DEBUG in .env
```

All operations logged to:
- Console (immediate feedback)
- File: `logs/rag_system.log` (persistent)

## 📦 Dependencies

Core packages (no version pins to avoid conflicts):
- `langchain`, `langchain-core`, `langchain-chroma`, `langchain-text-splitters`
- `chromadb` - Vector database
- `sentence-transformers` - Embeddings
- `pymupdf` - PDF processing
- `mistune` - Markdown parsing
- `pydantic`, `pydantic-settings` - Data validation
- `python-dotenv` - Environment configuration