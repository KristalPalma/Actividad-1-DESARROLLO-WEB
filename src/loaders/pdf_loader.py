"""
PDF Loader module using PyMuPDF for document extraction.
Extracts text, metadata, tables, and images from PDF files.
"""
import logging
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import fitz  # PyMuPDF
from langchain_core.documents import Document

from src.parsers.element_extractor import ElementExtractor

logger = logging.getLogger("RAG.loaders.pdf_loader")


class PDFLoader:
    """
    Loader for PDF documents using PyMuPDF.
    Extracts text, metadata, tables, images, and document structure.
    """
    
    def __init__(
        self,
        extract_images: bool = True,
        image_resolution: int = 150,
        max_pages: Optional[int] = None
    ):
        """
        Initialize PDF loader.
        
        Args:
            extract_images: Whether to extract images from PDF
            image_resolution: Resolution for extracted images (DPI)
            max_pages: Maximum number of pages to process (None = all)
        """
        self.extract_images = extract_images
        self.image_resolution = image_resolution
        self.max_pages = max_pages
        self.logger = logger
        self.element_extractor = ElementExtractor()
    
    def load(self, file_path: str) -> List[Document]:
        """
        Load and process a PDF document.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects with metadata
            
        Raises:
            FileNotFoundError: If PDF file not found
            ValueError: If PDF is corrupted or unreadable
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            self.logger.error(f"PDF file not found: {file_path}")
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if file_path.suffix.lower() != '.pdf':
            self.logger.error(f"File is not a PDF: {file_path}")
            raise ValueError(f"File is not a PDF: {file_path}")
        
        self.logger.info(f"Loading PDF: {file_path}")
        
        try:
            pdf_document = fitz.open(file_path)
        except Exception as e:
            self.logger.error(f"Failed to open PDF: {e}")
            raise ValueError(f"Failed to open PDF: {e}")
        
        # Extract metadata
        metadata = self._extract_metadata(pdf_document, file_path)
        self.logger.info(f"PDF Metadata: {metadata}")
        
        # Determine pages to process
        total_pages = len(pdf_document)
        pages_to_process = min(total_pages, self.max_pages) if self.max_pages else total_pages
        
        self.logger.info(f"Processing {pages_to_process} pages out of {total_pages}")
        
        # Process pages
        documents = []
        page_contents = []
        
        for page_num in range(pages_to_process):
            page = pdf_document[page_num]
            self.logger.debug(f"Processing page {page_num + 1}/{pages_to_process}")
            
            # Extract text
            text = page.get_text()
            
            # Extract images if requested
            images_data = []
            if self.extract_images:
                images_data = self._extract_images(page, page_num, file_path)
            
            # Extract tables
            tables = self._extract_tables(page, page_num)
            
            # Create document for this page
            page_metadata = {
                **metadata,
                "page": page_num + 1,
                "total_pages": pages_to_process,
                "element_type": "page_content",
                "source": str(file_path),
                "file_name": file_path.name,
                "file_size": file_path.stat().st_size,
                "load_timestamp": datetime.now().isoformat(),
                "images_count": len(images_data),
                "tables_count": len(tables)
            }
            
            page_contents.append({
                "page_num": page_num + 1,
                "text": text,
                "images": images_data,
                "tables": tables
            })
            
            # Extract elements from page text
            elements = self.element_extractor.extract_all_elements(text)
            page_metadata["elements_found"] = {
                "headings": len(elements.get("headings", [])),
                "paragraphs": len(elements.get("paragraphs", [])),
                "lists": len(elements.get("lists", [])),
                "code_blocks": len(elements.get("code_blocks", [])),
                "links": len(elements.get("links", []))
            }
            
            doc = Document(
                page_content=text,
                metadata=page_metadata
            )
            documents.append(doc)
        
        # Create full document metadata
        full_metadata = {
            **metadata,
            "total_pages": pages_to_process,
            "element_type": "full_document",
            "source": str(file_path),
            "file_name": file_path.name,
            "file_size": file_path.stat().st_size,
            "load_timestamp": datetime.now().isoformat(),
            "pages_processed": pages_to_process
        }
        
        # Combine all text
        full_text = "\n\n".join(
            page["text"] for page in page_contents
        )
        
        # Extract overall elements
        all_elements = self.element_extractor.extract_all_elements(full_text)
        full_metadata["elements_summary"] = {
            "headings": len(all_elements.get("headings", [])),
            "paragraphs": len(all_elements.get("paragraphs", [])),
            "lists": len(all_elements.get("lists", [])),
            "code_blocks": len(all_elements.get("code_blocks", [])),
            "links": len(all_elements.get("links", []))
        }
        
        full_doc = Document(
            page_content=full_text,
            metadata=full_metadata
        )
        
        # Add full document at the beginning
        documents.insert(0, full_doc)
        
        self.logger.info(
            f"Successfully loaded PDF: {len(documents)} document objects created"
        )
        
        pdf_document.close()
        return documents
    
    def _extract_metadata(
        self,
        pdf_document: fitz.Document,
        file_path: Path
    ) -> Dict[str, Any]:
        """
        Extract metadata from PDF document.
        
        Args:
            pdf_document: PyMuPDF document object
            file_path: Path to PDF file
            
        Returns:
            Dictionary with PDF metadata
        """
        metadata = pdf_document.metadata or {}
        
        # Enrich with file system metadata
        stat_info = file_path.stat()
        
        return {
            "title": metadata.get("title", file_path.stem),
            "author": metadata.get("author", "Unknown"),
            "subject": metadata.get("subject", ""),
            "keywords": metadata.get("keywords", ""),
            "creator": metadata.get("creator", ""),
            "producer": metadata.get("producer", ""),
            "creation_date": str(metadata.get("creationDate", "")) if metadata.get("creationDate") else None,
            "modification_date": str(metadata.get("modDate", "")) if metadata.get("modDate") else None,
            "file_created": datetime.fromtimestamp(stat_info.st_ctime).isoformat(),
            "file_modified": datetime.fromtimestamp(stat_info.st_mtime).isoformat(),
            "document_type": "pdf"
        }
    
    def _extract_images(
        self,
        page: fitz.Page,
        page_num: int,
        file_path: Path
    ) -> List[Dict[str, Any]]:
        """
        Extract images from a PDF page.
        
        Args:
            page: PyMuPDF page object
            page_num: Page number (0-indexed)
            file_path: Path to PDF file
            
        Returns:
            List of image metadata dictionaries
        """
        images = []
        
        try:
            # Get image references
            image_list = page.get_images()
            
            for img_index, img_ref in enumerate(image_list):
                try:
                    # Get image dimensions from page
                    rect = page.get_image_bbox(img_ref)
                    
                    # Get actual image data
                    xref = img_ref[0]
                    pix = fitz.Pixmap(page.parent, xref)
                    
                    image_info = {
                        "page": page_num + 1,
                        "index": img_index,
                        "width": pix.width,
                        "height": pix.height,
                        "format": pix.ics,
                        "bbox": {
                            "x0": rect.x0,
                            "y0": rect.y0,
                            "x1": rect.x1,
                            "y1": rect.y1
                        },
                        "alt_text": f"Image {img_index + 1} from page {page_num + 1}",
                        "xref": xref
                    }
                    
                    images.append(image_info)
                    self.logger.debug(
                        f"Found image on page {page_num + 1}: "
                        f"{pix.width}x{pix.height} ({pix.ics})"
                    )
                    
                except Exception as e:
                    self.logger.warning(
                        f"Failed to extract image {img_index} from page "
                        f"{page_num + 1}: {e}"
                    )
                    continue
        
        except Exception as e:
            self.logger.warning(f"Error extracting images from page {page_num + 1}: {e}")
        
        return images
    
    def _extract_tables(
        self,
        page: fitz.Page,
        page_num: int
    ) -> List[Dict[str, Any]]:
        """
        Extract tables from a PDF page.
        
        Args:
            page: PyMuPDF page object
            page_num: Page number (0-indexed)
            
        Returns:
            List of table data dictionaries
        """
        tables = []
        
        try:
            # Find tables in page
            tabs = page.find_tables()
            
            for table_index, table in enumerate(tabs):
                table_data = table.extract()
                
                if table_data:
                    table_info = {
                        "page": page_num + 1,
                        "index": table_index,
                        "rows": len(table_data),
                        "columns": len(table_data[0]) if table_data else 0,
                        "data": table_data,
                        "bbox": table.bbox
                    }
                    
                    tables.append(table_info)
                    self.logger.debug(
                        f"Found table on page {page_num + 1}: "
                        f"{len(table_data)} rows × {len(table_data[0]) if table_data else 0} columns"
                    )
        
        except Exception as e:
            self.logger.warning(f"Error extracting tables from page {page_num + 1}: {e}")
        
        return tables
    
    def load_file_with_metadata_json(
        self,
        file_path: str,
        metadata_output_dir: Optional[str] = None
    ) -> Tuple[List[Document], Dict[str, Any]]:
        """
        Load PDF and save metadata to JSON file.
        
        Args:
            file_path: Path to PDF file
            metadata_output_dir: Directory to save metadata JSON
            
        Returns:
            Tuple of (documents list, metadata dictionary)
        """
        documents = self.load(file_path)
        
        # Collect all metadata
        all_metadata = {
            "file": str(file_path),
            "load_timestamp": datetime.now().isoformat(),
            "total_documents": len(documents),
            "documents": [doc.metadata for doc in documents]
        }
        
        # Save to JSON if directory specified
        if metadata_output_dir:
            output_dir = Path(metadata_output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            file_name = Path(file_path).stem
            json_path = output_dir / f"{file_name}_metadata.json"
            
            try:
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(all_metadata, f, indent=2, ensure_ascii=False, default=str)
                
                self.logger.info(f"Metadata saved to: {json_path}")
            except Exception as e:
                self.logger.error(f"Failed to save metadata JSON: {e}")
        
        return documents, all_metadata
