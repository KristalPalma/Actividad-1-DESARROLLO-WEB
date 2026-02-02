"""
Configuration and settings module for RAG system.
Loads environment variables and provides centralized configuration.
"""
import os
import logging
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    """
    
    # ====================
    # Embedding Models
    # ====================
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        env="EMBEDDING_MODEL_NAME"
    )
    embedding_dimension: int = Field(default=384, env="EMBEDDING_DIMENSION")
    
    # ====================
    # ChromaDB Configuration
    # ====================
    chroma_db_path: str = Field(default="./chroma_db", env="CHROMA_DB_PATH")
    chroma_collection_name: str = Field(
        default="documents",
        env="CHROMA_COLLECTION_NAME"
    )
    chroma_persist_directory: str = Field(
        default="./chroma_db",
        env="CHROMA_PERSIST_DIRECTORY"
    )
    
    # ====================
    # Document Processing
    # ====================
    chunk_size: int = Field(default=1000, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, env="CHUNK_OVERLAP")
    document_source_path: str = Field(
        default="./documents",
        env="DOCUMENT_SOURCE_PATH"
    )
    
    # ====================
    # Logging Configuration
    # ====================
    log_level: str = Field(default="DEBUG", env="LOG_LEVEL")
    log_file_path: str = Field(default="./logs", env="LOG_FILE_PATH")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT"
    )
    
    # ====================
    # PDF Processing
    # ====================
    pdf_max_pages: Optional[int] = Field(default=None, env="PDF_MAX_PAGES")
    pdf_extract_images: bool = Field(default=True, env="PDF_EXTRACT_IMAGES")
    pdf_image_resolution: int = Field(default=150, env="PDF_IMAGE_RESOLUTION")
    
    # ====================
    # Markdown Processing
    # ====================
    markdown_parse_frontmatter: bool = Field(
        default=True,
        env="MARKDOWN_PARSE_FRONTMATTER"
    )
    markdown_extract_code: bool = Field(default=True, env="MARKDOWN_EXTRACT_CODE")
    
    # ====================
    # Metadata Storage
    # ====================
    metadata_json_path: str = Field(default="./metadata", env="METADATA_JSON_PATH")
    metadata_include_timestamps: bool = Field(
        default=True,
        env="METADATA_INCLUDE_TIMESTAMPS"
    )
    
    @field_validator("pdf_max_pages", mode="before")
    @classmethod
    def validate_pdf_max_pages(cls, v):
        """Convert empty string to None for pdf_max_pages."""
        if v == "" or v == "None":
            return None
        if isinstance(v, str):
            return int(v)
        return v
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False
    }


def setup_logging(
    log_level: str = "DEBUG",
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Configure logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path for logging output
        
    Returns:
        Configured logger instance
    """
    settings = Settings()
    
    # Create logs directory if it doesn't exist
    log_dir = Path(settings.log_file_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    logger = logging.getLogger("RAG")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_format = logging.Formatter(settings.log_format)
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is None:
        log_file = log_dir / "rag_system.log"
    else:
        log_file = log_dir / log_file
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, log_level.upper()))
    file_handler.setFormatter(console_format)
    logger.addHandler(file_handler)
    
    logger.info(f"Logging configured at {log_level} level")
    logger.info(f"Log file: {log_file}")
    
    return logger


# Initialize settings
settings = Settings()

# Initialize logger
logger = setup_logging(settings.log_level)
