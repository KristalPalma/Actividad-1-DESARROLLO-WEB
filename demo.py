"""
Demo script - Demonstración del módulo de carga del RAG System
Muestra cómo utilizar PDFLoader, MarkdownLoader y ElementExtractor
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import settings, logger
from src.loaders import PDFLoader, MarkdownLoader
from src.parsers import ElementExtractor


def demo_element_extractor():
    """Demostración del ElementExtractor."""
    logger.info("=" * 80)
    logger.info("DEMO: ElementExtractor")
    logger.info("=" * 80)
    
    # Texto de ejemplo
    example_text = """
# Introducción al Python

Este documento explora los conceptos fundamentales de Python.

## Variables y Tipos

Las variables en Python se declaran simplemente asignando un valor.

- Variable entera
- Variable flotante
- Variable de cadena

### Código Ejemplo

```python
# Esto es un comentario
nombre = "Juan"
edad = 30
print(f"Hola, soy {nombre} y tengo {edad} años")
```

## Funciones

Las funciones se definen con la palabra clave `def`.

Aquí hay un párrafo más largo sobre funciones. Las funciones son bloques de código
reutilizables que realizan tareas específicas. Pueden tomar parámetros y devolver valores.

[Documentación oficial](https://docs.python.org)

### Otro ejemplo

```javascript
// Código en JavaScript
function saludar(nombre) {
    return `Hola, ${nombre}!`;
}
```
"""
    
    extractor = ElementExtractor()
    elements = extractor.extract_all_elements(example_text)
    
    logger.info(f"Headings encontrados: {len(elements['headings'])}")
    for heading in elements['headings']:
        logger.info(f"  - {heading.metadata['level']}: {heading.content}")
    
    logger.info(f"\nParagraphs encontrados: {len(elements['paragraphs'])}")
    for i, para in enumerate(elements['paragraphs'][:2]):  # Show first 2
        logger.info(f"  - {para.content[:60]}...")
    
    logger.info(f"\nLists encontrados: {len(elements['lists'])}")
    for lst in elements['lists']:
        logger.info(f"  - Tipo: {lst.metadata['type']}, Items: {lst.metadata['item_count']}")
    
    logger.info(f"\nCode blocks encontrados: {len(elements['code_blocks'])}")
    for code in elements['code_blocks']:
        logger.info(f"  - Lenguaje: {code.metadata['language']}, Líneas: {code.metadata['line_count']}")
    
    logger.info(f"\nLinks encontrados: {len(elements['links'])}")
    for link in elements['links']:
        logger.info(f"  - {link['text']}: {link['url']}")


def demo_pdf_loader():
    """Demostración del PDFLoader (requiere archivo PDF)."""
    logger.info("\n" + "=" * 80)
    logger.info("DEMO: PDFLoader")
    logger.info("=" * 80)
    
    pdf_path = Path("documents/ejemplo.pdf")
    
    if not pdf_path.exists():
        logger.warning(f"Archivo PDF no encontrado: {pdf_path}")
        logger.info("Para probar el PDFLoader, coloca un archivo PDF en ./documents/ejemplo.pdf")
        return
    
    pdf_loader = PDFLoader(
        extract_images=True,
        image_resolution=150,
        max_pages=None
    )
    
    try:
        logger.info(f"Cargando PDF: {pdf_path}")
        documents, metadata = pdf_loader.load_file_with_metadata_json(
            str(pdf_path),
            metadata_output_dir="./metadata"
        )
        
        logger.info(f"PDF cargado exitosamente: {len(documents)} documentos creados")
        
        for i, doc in enumerate(documents[:3]):  # Show first 3
            logger.info(f"\nDocumento {i}:")
            logger.info(f"  - Tipo: {doc.metadata.get('element_type')}")
            logger.info(f"  - Página: {doc.metadata.get('page')}")
            logger.info(f"  - Contenido: {len(doc.page_content)} caracteres")
            if 'elements_found' in doc.metadata:
                logger.info(f"  - Elementos: {doc.metadata['elements_found']}")
            elif 'elements_summary' in doc.metadata:
                logger.info(f"  - Resumen de elementos: {doc.metadata['elements_summary']}")
        
        logger.info("\nMetadata guardada en: ./metadata/ejemplo_metadata.json")
    
    except Exception as e:
        logger.error(f"Error cargando PDF: {e}")


def demo_markdown_loader():
    """Demostración del MarkdownLoader (requiere archivo Markdown)."""
    logger.info("\n" + "=" * 80)
    logger.info("DEMO: MarkdownLoader")
    logger.info("=" * 80)
    
    md_path = Path("documents/ejemplo.md")
    
    if not md_path.exists():
        logger.warning(f"Archivo Markdown no encontrado: {md_path}")
        logger.info("Creando archivo de ejemplo...")
        
        example_content = '''---
title: Ejemplo de Documento
author: Usuario
date: 2026-02-02
tags: [demo, ejemplo, test]
---

# Documento de Ejemplo

Este es un documento de ejemplo en Markdown.

## Sección 1

Contenido de la sección 1.

- Item 1
- Item 2
- Item 3

## Sección 2

Contenido de la sección 2.

```python
# Código de ejemplo
print("Hola, mundo!")
```

[Link de ejemplo](https://example.com)
'''
        
        documents_dir = Path("documents")
        documents_dir.mkdir(exist_ok=True)
        
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(example_content)
        
        logger.info(f"Archivo de ejemplo creado: {md_path}")
    
    md_loader = MarkdownLoader(
        parse_frontmatter=True,
        extract_code=True
    )
    
    try:
        logger.info(f"Cargando Markdown: {md_path}")
        documents, metadata = md_loader.load_file_with_metadata_json(
            str(md_path),
            metadata_output_dir="./metadata"
        )
        
        logger.info(f"Markdown cargado exitosamente: {len(documents)} documentos creados")
        
        for i, doc in enumerate(documents):
            logger.info(f"\nDocumento {i}:")
            logger.info(f"  - Tipo: {doc.metadata.get('element_type')}")
            if doc.metadata.get('element_type') == 'section':
                logger.info(f"  - Sección: {doc.metadata.get('section_title')}")
            logger.info(f"  - Contenido: {len(doc.page_content)} caracteres")
            if 'elements_found' in doc.metadata:
                logger.info(f"  - Elementos: {doc.metadata['elements_found']}")
            elif 'elements_summary' in doc.metadata:
                logger.info(f"  - Resumen de elementos: {doc.metadata['elements_summary']}")
        
        logger.info("\nMetadata guardada en: ./metadata/ejemplo_metadata.json")
        
        # Mostrar code blocks
        code_blocks = md_loader.extract_code_blocks_detailed(
            documents[0].page_content
        )
        if code_blocks:
            logger.info(f"\nCode blocks encontrados: {len(code_blocks)}")
            for block in code_blocks:
                logger.info(f"  - Lenguaje: {block['language']}, Líneas: {block['line_count']}")
    
    except Exception as e:
        logger.error(f"Error cargando Markdown: {e}")


def main():
    """Función principal de demostración."""
    logger.info("\n" + "=" * 80)
    logger.info("RAG SYSTEM - DEMO MÓDULO DE CARGA")
    logger.info("=" * 80)
    logger.info(f"Configuración:")
    logger.info(f"  - Embedding Model: {settings.embedding_model_name}")
    logger.info(f"  - Chunk Size: {settings.chunk_size}")
    logger.info(f"  - Chunk Overlap: {settings.chunk_overlap}")
    logger.info(f"  - Log Level: {settings.log_level}")
    
    # Ejecutar demostraciones
    demo_element_extractor()
    demo_markdown_loader()
    demo_pdf_loader()
    
    logger.info("\n" + "=" * 80)
    logger.info("DEMO COMPLETADA")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
