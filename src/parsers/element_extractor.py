"""
Element extractor module for identifying advanced document elements.
Extracts headings, paragraphs, lists, tables, images, and code blocks.
"""
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

logger = logging.getLogger("RAG.parsers.element_extractor")


class ElementType(Enum):
    """Enumeration of document element types."""
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    IMAGE = "image"
    CODE = "code"
    LINK = "link"
    QUOTE = "quote"


@dataclass
class Element:
    """
    Represents a document element with metadata.
    """
    element_type: str
    content: str
    position: int
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert element to dictionary."""
        return asdict(self)


@dataclass
class HeadingElement(Element):
    """Heading element with level information."""
    pass


@dataclass
class ParagraphElement(Element):
    """Paragraph element."""
    pass


@dataclass
class ListElement(Element):
    """List element with items."""
    pass


@dataclass
class TableElement(Element):
    """Table element with rows and columns."""
    pass


@dataclass
class ImageElement(Element):
    """Image element with dimensions and position."""
    pass


@dataclass
class CodeElement(Element):
    """Code element with language and metadata."""
    pass


class ElementExtractor:
    """
    Extracts and identifies advanced elements from document content.
    """
    
    def __init__(self):
        """Initialize element extractor."""
        self.logger = logger
        self.elements: List[Element] = []
        self.position_counter = 0
    
    def extract_headings(
        self,
        text: str,
        heading_markers: Dict[str, str] = None
    ) -> List[HeadingElement]:
        """
        Extract heading elements from text.
        
        Args:
            text: Document text containing headings
            heading_markers: Dictionary mapping heading patterns to levels
            
        Returns:
            List of HeadingElement objects
        """
        if heading_markers is None:
            heading_markers = {
                "#": "h1",
                "##": "h2",
                "###": "h3",
                "####": "h4",
                "#####": "h5",
                "######": "h6",
            }
        
        headings = []
        lines = text.split('\n')
        
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            for marker, level in heading_markers.items():
                if stripped.startswith(marker + " "):
                    heading_text = stripped[len(marker):].strip()
                    heading = HeadingElement(
                        element_type=ElementType.HEADING.value,
                        content=heading_text,
                        position=self.position_counter,
                        metadata={
                            "level": level,
                            "marker": marker,
                            "line_number": idx + 1
                        }
                    )
                    headings.append(heading)
                    self.logger.debug(
                        f"Extracted heading: {level} - {heading_text[:50]}"
                    )
                    break
        
        self.elements.extend(headings)
        return headings
    
    def extract_paragraphs(
        self,
        text: str,
        min_length: int = 10
    ) -> List[ParagraphElement]:
        """
        Extract paragraph elements from text.
        
        Args:
            text: Document text
            min_length: Minimum paragraph length
            
        Returns:
            List of ParagraphElement objects
        """
        paragraphs = []
        # Split by double newlines
        parts = text.split('\n\n')
        
        for idx, part in enumerate(parts):
            cleaned = part.strip()
            if len(cleaned) >= min_length and not cleaned.startswith('#'):
                paragraph = ParagraphElement(
                    element_type=ElementType.PARAGRAPH.value,
                    content=cleaned,
                    position=self.position_counter,
                    metadata={
                        "length": len(cleaned),
                        "word_count": len(cleaned.split()),
                        "index": idx
                    }
                )
                paragraphs.append(paragraph)
                self.logger.debug(
                    f"Extracted paragraph: {len(cleaned)} chars, "
                    f"{len(cleaned.split())} words"
                )
        
        self.elements.extend(paragraphs)
        return paragraphs
    
    def extract_lists(self, text: str) -> List[ListElement]:
        """
        Extract list elements from text.
        
        Args:
            text: Document text containing lists
            
        Returns:
            List of ListElement objects
        """
        lists = []
        lines = text.split('\n')
        current_list: List[str] = []
        list_type = None
        
        for line in lines:
            stripped = line.lstrip()
            
            # Check for unordered list items
            if stripped.startswith(('- ', '* ', '+ ')):
                if list_type != 'unordered' and current_list:
                    # Save previous list
                    lists.append(self._create_list_element(
                        current_list, list_type
                    ))
                    current_list = []
                
                list_type = 'unordered'
                current_list.append(stripped[2:].strip())
            
            # Check for ordered list items
            elif any(stripped.startswith(f"{i}. ") for i in range(1, 10)):
                if list_type != 'ordered' and current_list:
                    lists.append(self._create_list_element(
                        current_list, list_type
                    ))
                    current_list = []
                
                list_type = 'ordered'
                # Remove number and dot
                item_text = stripped.split('. ', 1)[1] if '. ' in stripped else stripped
                current_list.append(item_text.strip())
            
            elif current_list and not stripped:
                # Empty line might end list
                continue
            
            elif current_list and not stripped.startswith(('-', '*', '+')):
                if list_type == 'unordered' or (
                    list_type == 'ordered' and not any(
                        stripped.startswith(f"{i}. ") for i in range(1, 10)
                    )
                ):
                    # End of list
                    lists.append(self._create_list_element(
                        current_list, list_type
                    ))
                    current_list = []
                    list_type = None
        
        # Save final list if exists
        if current_list:
            lists.append(self._create_list_element(current_list, list_type))
        
        self.elements.extend(lists)
        return lists
    
    def _create_list_element(
        self,
        items: List[str],
        list_type: Optional[str]
    ) -> ListElement:
        """Helper to create list element."""
        list_content = "\n".join(items)
        list_elem = ListElement(
            element_type=ElementType.LIST.value,
            content=list_content,
            position=self.position_counter,
            metadata={
                "type": list_type or "unordered",
                "item_count": len(items),
                "items": items
            }
        )
        self.logger.debug(
            f"Extracted list: type={list_type}, items={len(items)}"
        )
        return list_elem
    
    def extract_tables(
        self,
        table_data: List[List[str]]
    ) -> Optional[TableElement]:
        """
        Extract table element from structured data.
        
        Args:
            table_data: 2D list of table content
            
        Returns:
            TableElement object or None if invalid
        """
        if not table_data or len(table_data) < 2:
            self.logger.warning("Invalid table data provided")
            return None
        
        headers = table_data[0]
        rows = table_data[1:]
        
        # Format table as markdown
        table_text = " | ".join(headers) + "\n"
        table_text += " | ".join(["-"] * len(headers)) + "\n"
        for row in rows:
            table_text += " | ".join(row) + "\n"
        
        table_elem = TableElement(
            element_type=ElementType.TABLE.value,
            content=table_text.strip(),
            position=self.position_counter,
            metadata={
                "headers": headers,
                "row_count": len(rows),
                "column_count": len(headers),
                "rows": rows
            }
        )
        
        self.logger.debug(
            f"Extracted table: {len(rows)} rows × {len(headers)} columns"
        )
        self.elements.append(table_elem)
        return table_elem
    
    def extract_images(
        self,
        image_references: List[Dict[str, Any]]
    ) -> List[ImageElement]:
        """
        Extract image elements with metadata.
        
        Args:
            image_references: List of image metadata dictionaries
            
        Returns:
            List of ImageElement objects
        """
        images = []
        
        for ref in image_references:
            image_elem = ImageElement(
                element_type=ElementType.IMAGE.value,
                content=ref.get('alt_text', 'Image'),
                position=self.position_counter,
                metadata={
                    "path": ref.get('path'),
                    "url": ref.get('url'),
                    "width": ref.get('width'),
                    "height": ref.get('height'),
                    "alt_text": ref.get('alt_text'),
                    "format": ref.get('format'),
                    "page": ref.get('page'),
                    "position": ref.get('position')
                }
            )
            images.append(image_elem)
            self.logger.debug(
                f"Extracted image: {ref.get('path', ref.get('url', 'unknown'))}"
            )
        
        self.elements.extend(images)
        return images
    
    def extract_code_blocks(
        self,
        text: str,
        markdown_style: bool = True
    ) -> List[CodeElement]:
        """
        Extract code blocks from text.
        
        Args:
            text: Document text containing code blocks
            markdown_style: Whether to parse markdown-style code blocks
            
        Returns:
            List of CodeElement objects
        """
        code_blocks = []
        lines = text.split('\n')
        in_code_block = False
        current_code: List[str] = []
        code_language = "plaintext"
        
        for line in lines:
            if markdown_style and line.startswith('```'):
                if not in_code_block:
                    in_code_block = True
                    # Extract language
                    lang_part = line[3:].strip()
                    code_language = lang_part if lang_part else "plaintext"
                else:
                    in_code_block = False
                    if current_code:
                        code_elem = CodeElement(
                            element_type=ElementType.CODE.value,
                            content='\n'.join(current_code),
                            position=self.position_counter,
                            metadata={
                                "language": code_language,
                                "line_count": len(current_code)
                            }
                        )
                        code_blocks.append(code_elem)
                        self.logger.debug(
                            f"Extracted code block: {code_language}, "
                            f"{len(current_code)} lines"
                        )
                    current_code = []
                    code_language = "plaintext"
            elif in_code_block:
                current_code.append(line)
        
        self.elements.extend(code_blocks)
        return code_blocks
    
    def extract_links(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract links from text.
        
        Args:
            text: Document text containing links
            
        Returns:
            List of link dictionaries
        """
        import re
        
        links = []
        # Markdown link pattern: [text](url)
        markdown_pattern = r'\[([^\]]+)\]\(([^)]+)\)'
        # URL pattern: http(s)://...
        url_pattern = r'https?://[^\s]+'
        
        # Find markdown-style links
        for match in re.finditer(markdown_pattern, text):
            link_dict = {
                "text": match.group(1),
                "url": match.group(2),
                "style": "markdown",
                "position": match.start()
            }
            links.append(link_dict)
            self.logger.debug(f"Extracted link: {match.group(2)}")
        
        # Find plain URLs
        for match in re.finditer(url_pattern, text):
            url = match.group(0)
            # Check if not already in markdown links
            if not any(l['url'] == url for l in links):
                link_dict = {
                    "text": url,
                    "url": url,
                    "style": "plain",
                    "position": match.start()
                }
                links.append(link_dict)
                self.logger.debug(f"Extracted URL: {url}")
        
        return links
    
    def extract_all_elements(self, text: str) -> Dict[str, List[Any]]:
        """
        Extract all document elements.
        
        Args:
            text: Document text
            
        Returns:
            Dictionary with all extracted elements by type
        """
        self.logger.info("Starting element extraction from text")
        self.elements.clear()
        
        result = {
            "headings": self.extract_headings(text),
            "paragraphs": self.extract_paragraphs(text),
            "lists": self.extract_lists(text),
            "code_blocks": self.extract_code_blocks(text),
            "links": self.extract_links(text)
        }
        
        self.logger.info(
            f"Element extraction complete. Found: "
            f"{len(result['headings'])} headings, "
            f"{len(result['paragraphs'])} paragraphs, "
            f"{len(result['lists'])} lists, "
            f"{len(result['code_blocks'])} code blocks, "
            f"{len(result['links'])} links"
        )
        
        return result
    
    def get_elements_as_json(self) -> str:
        """
        Serialize all extracted elements to JSON.
        
        Returns:
            JSON string of all elements
        """
        elements_dict = [elem.to_dict() for elem in self.elements]
        return json.dumps(elements_dict, indent=2, default=str)
    
    def clear(self):
        """Clear extracted elements."""
        self.elements.clear()
        self.position_counter = 0
