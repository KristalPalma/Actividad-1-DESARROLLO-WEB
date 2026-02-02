"""
Markdown Loader module using Mistune for document parsing.
Extracts structured content, code blocks, frontmatter, and metadata.
"""
import logging
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import yaml
from langchain_core.documents import Document

from src.parsers.element_extractor import ElementExtractor

logger = logging.getLogger("RAG.loaders.markdown_loader")


class MarkdownLoader:
    """
    Loader for Markdown documents.
    Extracts structured content, code blocks, frontmatter YAML, and links.
    """
    
    def __init__(
        self,
        parse_frontmatter: bool = True,
        extract_code: bool = True
    ):
        """
        Initialize Markdown loader.
        
        Args:
            parse_frontmatter: Whether to parse YAML frontmatter
            extract_code: Whether to extract code blocks
        """
        self.parse_frontmatter = parse_frontmatter
        self.extract_code = extract_code
        self.logger = logger
        self.element_extractor = ElementExtractor()
    
    def load(self, file_path: str) -> List[Document]:
        """
        Load and process a Markdown document.
        
        Args:
            file_path: Path to the Markdown file
            
        Returns:
            List of Document objects with metadata
            
        Raises:
            FileNotFoundError: If Markdown file not found
            ValueError: If file is not readable
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            self.logger.error(f"Markdown file not found: {file_path}")
            raise FileNotFoundError(f"Markdown file not found: {file_path}")
        
        if file_path.suffix.lower() != '.md':
            self.logger.error(f"File is not a Markdown file: {file_path}")
            raise ValueError(f"File is not a Markdown file: {file_path}")
        
        self.logger.info(f"Loading Markdown file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            self.logger.error(f"Failed to read Markdown file: {e}")
            raise ValueError(f"Failed to read Markdown file: {e}")
        
        # Extract frontmatter and body
        frontmatter = {}
        body = content
        
        if self.parse_frontmatter:
            frontmatter, body = self._extract_frontmatter(content)
            self.logger.debug(f"Frontmatter extracted: {list(frontmatter.keys())}")
        
        # Extract metadata
        file_metadata = self._extract_file_metadata(file_path, frontmatter)
        self.logger.info(f"File Metadata: {file_metadata}")
        
        # Extract elements from body
        elements = self.element_extractor.extract_all_elements(body)
        
        # Extract sections
        sections = self._extract_sections(body)
        self.logger.debug(f"Found {len(sections)} sections")
        
        # Create documents
        documents = []
        
        # Document 1: Full content
        full_metadata = {
            **file_metadata,
            "element_type": "full_document",
            "source": str(file_path),
            "file_name": file_path.name,
            "file_size": file_path.stat().st_size,
            "load_timestamp": datetime.now().isoformat(),
            "frontmatter": frontmatter,
            "sections_count": len(sections),
            "elements_summary": {
                "headings": len(elements.get("headings", [])),
                "paragraphs": len(elements.get("paragraphs", [])),
                "lists": len(elements.get("lists", [])),
                "code_blocks": len(elements.get("code_blocks", [])),
                "links": len(elements.get("links", []))
            }
        }
        
        full_doc = Document(
            page_content=body,
            metadata=full_metadata
        )
        documents.append(full_doc)
        
        # Document 2+: Per-section documents
        for section_idx, section in enumerate(sections):
            section_metadata = {
                **file_metadata,
                "element_type": "section",
                "source": str(file_path),
                "file_name": file_path.name,
                "load_timestamp": datetime.now().isoformat(),
                "section_index": section_idx,
                "section_title": section["title"],
                "section_level": section["level"],
                "frontmatter": frontmatter
            }
            
            # Extract elements from section
            section_elements = self.element_extractor.extract_all_elements(
                section["content"]
            )
            section_metadata["elements_found"] = {
                "headings": len(section_elements.get("headings", [])),
                "paragraphs": len(section_elements.get("paragraphs", [])),
                "lists": len(section_elements.get("lists", [])),
                "code_blocks": len(section_elements.get("code_blocks", [])),
                "links": len(section_elements.get("links", []))
            }
            
            section_doc = Document(
                page_content=section["content"],
                metadata=section_metadata
            )
            documents.append(section_doc)
        
        self.logger.info(
            f"Successfully loaded Markdown file: {len(documents)} document objects created"
        )
        
        return documents
    
    def _extract_frontmatter(
        self,
        content: str
    ) -> Tuple[Dict[str, Any], str]:
        """
        Extract YAML frontmatter from Markdown content.
        
        Args:
            content: Full Markdown content
            
        Returns:
            Tuple of (frontmatter dict, body text)
        """
        # Check for frontmatter markers
        if not content.startswith('---'):
            return {}, content
        
        # Find closing ---
        lines = content.split('\n')
        closing_idx = None
        
        for idx, line in enumerate(lines[1:], start=1):
            if line.strip() == '---':
                closing_idx = idx
                break
        
        if closing_idx is None:
            return {}, content
        
        # Extract frontmatter content
        frontmatter_text = '\n'.join(lines[1:closing_idx])
        body = '\n'.join(lines[closing_idx + 1:])
        
        try:
            frontmatter = yaml.safe_load(frontmatter_text) or {}
            self.logger.debug("Frontmatter parsed successfully")
        except yaml.YAMLError as e:
            self.logger.warning(f"Failed to parse YAML frontmatter: {e}")
            frontmatter = {}
        
        return frontmatter, body
    
    def _extract_file_metadata(
        self,
        file_path: Path,
        frontmatter: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract metadata from file and frontmatter.
        
        Args:
            file_path: Path to Markdown file
            frontmatter: Extracted frontmatter dictionary
            
        Returns:
            Dictionary with file metadata
        """
        stat_info = file_path.stat()
        
        metadata = {
            "title": frontmatter.get("title", file_path.stem),
            "author": frontmatter.get("author", "Unknown"),
            "description": frontmatter.get("description", ""),
            "tags": frontmatter.get("tags", []),
            "category": frontmatter.get("category", ""),
            "published_date": str(frontmatter.get("date", "")) if frontmatter.get("date") else None,
            "updated_date": str(frontmatter.get("updated", "")) if frontmatter.get("updated") else None,
            "file_created": datetime.fromtimestamp(stat_info.st_ctime).isoformat(),
            "file_modified": datetime.fromtimestamp(stat_info.st_mtime).isoformat(),
            "document_type": "markdown"
        }
        
        # Add any additional frontmatter fields
        for key, value in frontmatter.items():
            if key not in metadata and key not in [
                "title", "author", "description", "tags",
                "category", "date", "updated"
            ]:
                metadata[f"custom_{key}"] = value
        
        return metadata
    
    def _extract_sections(self, content: str) -> List[Dict[str, Any]]:
        """
        Extract sections based on headings.
        
        Args:
            content: Markdown body content
            
        Returns:
            List of section dictionaries with title and content
        """
        sections = []
        lines = content.split('\n')
        current_section = None
        current_content: List[str] = []
        
        for line in lines:
            # Check if line is a heading
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            
            if heading_match:
                # Save previous section
                if current_section is not None:
                    current_section["content"] = '\n'.join(current_content).strip()
                    sections.append(current_section)
                
                # Start new section
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                
                current_section = {
                    "title": title,
                    "level": level,
                    "content": ""
                }
                current_content = []
            else:
                if current_section is not None:
                    current_content.append(line)
        
        # Save last section
        if current_section is not None:
            current_section["content"] = '\n'.join(current_content).strip()
            sections.append(current_section)
        
        return sections
    
    def load_file_with_metadata_json(
        self,
        file_path: str,
        metadata_output_dir: Optional[str] = None
    ) -> Tuple[List[Document], Dict[str, Any]]:
        """
        Load Markdown and save metadata to JSON file.
        
        Args:
            file_path: Path to Markdown file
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
    
    def extract_code_blocks_detailed(
        self,
        content: str
    ) -> List[Dict[str, Any]]:
        """
        Extract detailed code block information.
        
        Args:
            content: Markdown content
            
        Returns:
            List of code block dictionaries with language and content
        """
        code_blocks = []
        lines = content.split('\n')
        in_code_block = False
        current_block: List[str] = []
        language = "plaintext"
        block_index = 0
        
        for line_num, line in enumerate(lines):
            if line.startswith('```'):
                if not in_code_block:
                    in_code_block = True
                    language = line[3:].strip() or "plaintext"
                else:
                    in_code_block = False
                    code_blocks.append({
                        "index": block_index,
                        "language": language,
                        "content": '\n'.join(current_block),
                        "line_start": line_num - len(current_block),
                        "line_end": line_num,
                        "line_count": len(current_block)
                    })
                    block_index += 1
                    current_block = []
                    language = "plaintext"
            elif in_code_block:
                current_block.append(line)
        
        self.logger.debug(f"Extracted {len(code_blocks)} code blocks")
        return code_blocks
