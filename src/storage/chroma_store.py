"""
RAG System - ChromaDB Storage Module
====================================
Handles vector storage with ChromaDB, embeddings, and temporal organization.

Features:
- Persistent vector database storage
- Sentence-Transformers embeddings (all-MiniLM-L6-v2)
- Temporal organization (YYYY/MM/DD structure)
- Date-based filtering and querying
- Batch operations for efficiency

Author: RAG System
Version: 1.0.0
"""

import logging
import json
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from datetime import datetime, timedelta
import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from ..chunking.chunker import Chunk


class HuggingFaceEmbeddings:
    """Wrapper for SentenceTransformers embeddings compatible with ChromaDB."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize embeddings model."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        return self.model.encode(texts, convert_to_tensor=False).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.model.encode([text], convert_to_tensor=False)[0].tolist()
    
    def __call__(self, text: str) -> List[float]:
        """Make the object callable for ChromaDB."""
        return self.embed_query(text)

# Configure logger
logger = logging.getLogger("RAG.storage.chroma_store")


def _filter_complex_metadata(metadata: Dict) -> Dict:
    """
    Filter out complex metadata types (lists, dicts) that ChromaDB doesn't support.
    ChromaDB only accepts: str, int, float, bool, or None.
    
    Args:
        metadata: Original metadata dictionary
    
    Returns:
        Filtered metadata with only supported types
    """
    filtered = {}
    for key, value in metadata.items():
        # Keep only simple types
        if isinstance(value, (str, int, float, bool, type(None))):
            filtered[key] = value
        else:
            # Convert complex types to string representation
            try:
                if isinstance(value, (list, dict)):
                    filtered[key] = json.dumps(value) if value else str(value)
                else:
                    filtered[key] = str(value)
            except Exception:
                filtered[key] = "unsupported_type"
    return filtered


class ChromaDBStore:
    """
    Vector database storage using ChromaDB with HuggingFace embeddings.
    
    Features:
    - Persistent storage with temporal organization
    - Efficient batch operations
    - Filtering by date and metadata
    - Similarity search capabilities
    - Collection management
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "documents"
    ):
        """
        Initialize ChromaDB store.
        
        Args:
            persist_directory: Directory for persistent storage
            embedding_model: HuggingFace model for embeddings
            collection_name: Default collection name
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.embedding_model_name = embedding_model
        self.collection_name = collection_name
        
        # Initialize embeddings
        logger.info(f"Loading embeddings model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        
        # Initialize ChromaDB client
        self.client = None
        self.db = None
        self.collection = None
        
        self._initialize_db()
        
        logger.info(f"ChromaDBStore initialized: {persist_directory}")
    
    def _initialize_db(self) -> None:
        """Initialize or load ChromaDB instance."""
        try:
            self.db = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory)
            )
            logger.info(f"ChromaDB loaded from {self.persist_directory}")
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {e}")
            raise
    
    def add_chunks(
        self,
        chunks: List[Chunk],
        collection_name: Optional[str] = None,
        use_temporal_prefix: bool = True
    ) -> List[str]:
        """
        Add chunks to the vector store.
        
        Args:
            chunks: List of Chunk objects to add
            collection_name: Optional specific collection name
            use_temporal_prefix: If True, organize by date (YYYY/MM/DD)
        
        Returns:
            List of chunk IDs that were added
        """
        if not chunks:
            logger.warning("No chunks provided to add_chunks()")
            return []
        
        collection = collection_name or self.collection_name
        
        logger.info(f"Adding {len(chunks)} chunks to collection '{collection}'")
        
        try:
            # Convert chunks to Document objects
            documents = []
            ids = []
            
            for chunk in chunks:
                # Prepare metadata with chunk info
                meta = chunk.metadata.copy()
                meta['chunk_number'] = str(chunk.chunk_number)
                meta['total_chunks'] = str(chunk.total_chunks)
                
                # Filter out complex metadata types (ChromaDB limitation)
                meta = _filter_complex_metadata(meta)
                
                # Create document with complete metadata
                doc = Document(
                    page_content=chunk.content,
                    metadata=meta
                )
                documents.append(doc)
                
                # Generate or use chunk ID
                chunk_id = chunk.chunk_id
                if use_temporal_prefix:
                    timestamp = chunk.metadata.get('file_created', datetime.now().isoformat())
                    date_str = timestamp.split('T')[0]  # Extract YYYY-MM-DD
                    temporal_id = f"{date_str}/{chunk_id}"
                    chunk_id = temporal_id
                
                ids.append(chunk_id)
            
            # Add to Chroma using add_texts() directly to avoid metadata conflict
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            added_ids = self.db.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Successfully added {len(added_ids)} chunks to ChromaDB")
            logger.debug(f"Added chunk IDs: {added_ids[:5]}..." if len(added_ids) > 5 else f"Added chunk IDs: {added_ids}")
            
            return added_ids
        
        except Exception as e:
            logger.error(f"Error adding chunks to ChromaDB: {e}", exc_info=True)
            raise
    
    def search_by_similarity(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for similar chunks using semantic similarity.
        
        Args:
            query: Query text
            top_k: Number of results to return
            filters: Optional metadata filters
        
        Returns:
            List of (chunk_id, similarity_score, metadata) tuples
        """
        logger.info(f"Searching for similarity to query: '{query[:50]}...' (top {top_k})")
        
        try:
            # Perform similarity search
            results = self.db.similarity_search_with_score(query, k=top_k)
            
            # Format results
            formatted_results = []
            for doc, score in results:
                result = (
                    doc.metadata.get('chunk_id', 'unknown'),
                    score,
                    doc.metadata
                )
                formatted_results.append(result)
            
            logger.info(f"Found {len(formatted_results)} similar results")
            return formatted_results
        
        except Exception as e:
            logger.error(f"Error in similarity search: {e}", exc_info=True)
            raise
    
    def search_by_date_range(
        self,
        start_date: str,
        end_date: str,
        top_k: int = 10
    ) -> List[Tuple[str, Dict]]:
        """
        Search for chunks within a date range.
        
        Args:
            start_date: Start date (YYYY-MM-DD format)
            end_date: End date (YYYY-MM-DD format)
            top_k: Maximum results to return
        
        Returns:
            List of (chunk_id, metadata) tuples
        """
        logger.info(f"Searching for chunks between {start_date} and {end_date}")
        
        try:
            # Get all documents and filter by date
            results = []
            
            # Try to use ChromaDB's filtering capabilities
            where_filter = {
                "$and": [
                    {"file_created": {"$gte": start_date}},
                    {"file_created": {"$lte": f"{end_date}T23:59:59"}}
                ]
            }
            
            # Query with filter
            collection = self.db.get_collection(name=self.collection_name)
            filtered_docs = collection.get(where=where_filter, limit=top_k)
            
            if filtered_docs and 'ids' in filtered_docs:
                for idx, doc_id in enumerate(filtered_docs['ids']):
                    metadata = filtered_docs['metadatas'][idx] if filtered_docs.get('metadatas') else {}
                    results.append((doc_id, metadata))
            
            logger.info(f"Found {len(results)} chunks in date range")
            return results
        
        except Exception as e:
            logger.warning(f"Date range filtering not available: {e}, returning empty results")
            return []
    
    def search_by_metadata(
        self,
        metadata_filter: Dict,
        top_k: int = 10
    ) -> List[Tuple[str, Dict]]:
        """
        Search for chunks by metadata criteria.
        
        Args:
            metadata_filter: Dictionary with filter criteria
            top_k: Maximum results to return
        
        Returns:
            List of (chunk_id, metadata) tuples
        """
        logger.info(f"Searching by metadata: {metadata_filter}")
        
        try:
            collection = self.db.get_collection(name=self.collection_name)
            
            # Build ChromaDB where filter
            where_filter = {}
            for key, value in metadata_filter.items():
                where_filter[key] = value
            
            # Query with filter
            filtered_docs = collection.get(where=where_filter, limit=top_k)
            
            results = []
            if filtered_docs and 'ids' in filtered_docs:
                for idx, doc_id in enumerate(filtered_docs['ids']):
                    metadata = filtered_docs['metadatas'][idx] if filtered_docs.get('metadatas') else {}
                    results.append((doc_id, metadata))
            
            logger.info(f"Found {len(results)} chunks matching metadata criteria")
            return results
        
        except Exception as e:
            logger.error(f"Error searching by metadata: {e}", exc_info=True)
            return []
    
    def get_collection_stats(self, collection_name: Optional[str] = None) -> Dict:
        """
        Get statistics about a collection.
        
        Args:
            collection_name: Collection name (default to configured collection)
        
        Returns:
            Dictionary with collection statistics
        """
        collection_name = collection_name or self.collection_name
        
        try:
            collection = self.db.get_collection(name=collection_name)
            
            # Count documents
            all_docs = collection.get()
            doc_count = len(all_docs.get('ids', [])) if all_docs else 0
            
            # Analyze metadata
            element_types = {}
            source_files = {}
            
            if all_docs and all_docs.get('metadatas'):
                for meta in all_docs['metadatas']:
                    elem_type = meta.get('element_type', 'unknown')
                    element_types[elem_type] = element_types.get(elem_type, 0) + 1
                    
                    source = meta.get('source', 'unknown')
                    source_files[source] = source_files.get(source, 0) + 1
            
            stats = {
                "collection_name": collection_name,
                "document_count": doc_count,
                "element_type_distribution": element_types,
                "source_file_distribution": source_files,
                "embedding_model": self.embedding_model_name,
                "storage_path": str(self.persist_directory)
            }
            
            logger.info(f"Collection stats: {doc_count} documents, types: {element_types}")
            return stats
        
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {
                "collection_name": collection_name,
                "document_count": 0,
                "error": str(e)
            }
    
    def delete_by_date_range(self, start_date: str, end_date: str) -> int:
        """
        Delete chunks within a date range.
        
        Args:
            start_date: Start date (YYYY-MM-DD format)
            end_date: End date (YYYY-MM-DD format)
        
        Returns:
            Number of documents deleted
        """
        logger.info(f"Deleting chunks between {start_date} and {end_date}")
        
        try:
            collection = self.db.get_collection(name=self.collection_name)
            
            # Get documents in range
            where_filter = {
                "$and": [
                    {"file_created": {"$gte": start_date}},
                    {"file_created": {"$lte": f"{end_date}T23:59:59"}}
                ]
            }
            
            docs_to_delete = collection.get(where=where_filter)
            
            if docs_to_delete and docs_to_delete.get('ids'):
                for doc_id in docs_to_delete['ids']:
                    collection.delete(ids=[doc_id])
                
                deleted_count = len(docs_to_delete['ids'])
                logger.info(f"Deleted {deleted_count} chunks")
                return deleted_count
            
            logger.info("No chunks found in date range to delete")
            return 0
        
        except Exception as e:
            logger.error(f"Error deleting by date range: {e}")
            return 0
    
    def export_collection_to_json(
        self,
        output_file: str,
        collection_name: Optional[str] = None,
        include_embeddings: bool = False
    ) -> str:
        """
        Export collection to JSON file.
        
        Args:
            output_file: Output file path
            collection_name: Collection name to export
            include_embeddings: Whether to include embedding vectors
        
        Returns:
            Path to exported file
        """
        collection_name = collection_name or self.collection_name
        
        logger.info(f"Exporting collection '{collection_name}' to {output_file}")
        
        try:
            # Get all documents from the ChromaDB store
            all_docs = self.db._collection.get(include=['embeddings'] if include_embeddings else [])
            
            export_data = {
                "collection_name": collection_name,
                "export_timestamp": datetime.now().isoformat(),
                "document_count": len(all_docs.get('ids', [])),
                "documents": []
            }
            
            if all_docs and all_docs.get('ids'):
                for idx, doc_id in enumerate(all_docs['ids']):
                    doc_data = {
                        "id": doc_id,
                        "content": all_docs['documents'][idx] if all_docs.get('documents') else "",
                        "metadata": all_docs['metadatas'][idx] if all_docs.get('metadatas') else {}
                    }
                    
                    if include_embeddings and all_docs.get('embeddings'):
                        doc_data['embedding'] = all_docs['embeddings'][idx]
                    
                    export_data['documents'].append(doc_data)
            
            # Save to file
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"Collection exported to {output_file} ({len(export_data['documents'])} documents)")
            return str(output_path)
        
        except Exception as e:
            logger.error(f"Error exporting collection: {e}")
            raise
    
    def get_all_collection_names(self) -> List[str]:
        """
        Get all available collection names.
        
        Returns:
            List of collection names
        """
        try:
            # This depends on ChromaDB version and implementation
            collections = self.db._client.list_collections() if hasattr(self.db, '_client') else []
            collection_names = [c.name for c in collections] if collections else [self.collection_name]
            logger.info(f"Available collections: {collection_names}")
            return collection_names
        except Exception as e:
            logger.warning(f"Could not list collections: {e}")
            return [self.collection_name]
    
    def persist(self) -> None:
        """Persist the database to disk."""
        try:
            if hasattr(self.db, 'persist'):
                self.db.persist()
                logger.info("Database persisted to disk")
            else:
                logger.info("Database auto-persists (ChromaDB 0.4+)")
        except Exception as e:
            logger.error(f"Error persisting database: {e}")
