"""
Optimized Document Chunking Strategy for Mixed Content Types

Provides specialized chunking for:
- Text content (semantic chunking with proper overlap)
- Table rows (no chunking - kept as semantic units)
- Code blocks (language-aware chunking)
- PDF content (larger chunks for context)
- Image descriptions (no chunking - kept complete)
"""

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from langchain_core.documents import Document
from typing import List, Dict, Callable


class ContentTypeChunker:
    """
    Smart chunker that applies different strategies based on content type.
    """
    
    def __init__(
        self,
        text_chunk_size: int = 800,
        text_chunk_overlap: int = 100,
        pdf_chunk_size: int = 1200,
        pdf_chunk_overlap: int = 150,
        code_chunk_size: int = 1000,
        code_chunk_overlap: int = 50,
        default_language: Language = Language.PYTHON,
    ):
        """
        Initialize chunkers for different content types.
        
        Args:
            text_chunk_size: Chunk size for regular text (increased from 200)
            text_chunk_overlap: Overlap for text chunks
            pdf_chunk_size: Larger chunks for PDF content
            pdf_chunk_overlap: Overlap for PDF chunks
            code_chunk_size: Chunk size for code blocks
            code_chunk_overlap: Overlap for code chunks
            default_language: Default programming language for code chunking
        """
        # Text chunker - respects natural boundaries
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=text_chunk_size,
            chunk_overlap=text_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,
            length_function=len,
        )
        
        # PDF chunker - larger chunks for better context
        self.pdf_splitter = RecursiveCharacterTextSplitter(
            chunk_size=pdf_chunk_size,
            chunk_overlap=pdf_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", "","."],
            add_start_index=True,
        )
        
        # Code chunker - language-aware
        self.code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=default_language,
            chunk_size=code_chunk_size,
            chunk_overlap=code_chunk_overlap,
        )
        
        # Content type routing
        self.chunking_strategies = {
            # No chunking - keep as semantic units
            "table_row": self._no_chunking,
            "spreadsheet_row": self._no_chunking,
            "image_analysis": self._no_chunking,
            "image": self._no_chunking,
            
            # Text chunking
            "text_only": self._chunk_text,
            "text_file": self._chunk_text,
            
            # PDF chunking (larger chunks)
            "pdf": self._chunk_pdf,
            
            # Code chunking
            "code": self._chunk_code,
            
            # Tables - keep complete
            "table": self._no_chunking,
            "spreadsheet_table": self._no_chunking,
        }
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents based on their content type.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents
        """
        chunked_docs = []
        
        for doc in documents:
            content_type = doc.metadata.get("content_type", "text_only")
            
            # Get appropriate chunking strategy
            strategy = self.chunking_strategies.get(
                content_type, 
                self._chunk_text  # default
            )
            
            # Apply chunking strategy
            chunks = strategy(doc)
            chunked_docs.extend(chunks)
        
        return chunked_docs
    
    def _no_chunking(self, doc: Document) -> List[Document]:
        """Keep document as-is without chunking."""
        return [doc]
    
    def _chunk_text(self, doc: Document) -> List[Document]:
        """Chunk text content with semantic boundaries."""
        if not doc.page_content.strip():
            return []
        
        chunks = self.text_splitter.split_documents([doc])
        
        # Add chunk metadata
        for idx, chunk in enumerate(chunks):
            chunk.metadata.update({
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunking_strategy": "text",
            })
        
        return chunks
    
    def _chunk_pdf(self, doc: Document) -> List[Document]:
        """Chunk PDF content with larger chunks for context."""
        if not doc.page_content.strip():
            return []
        
        chunks = self.pdf_splitter.split_documents([doc])
        
        # Add chunk metadata
        for idx, chunk in enumerate(chunks):
            chunk.metadata.update({
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunking_strategy": "pdf",
            })
        
        return chunks
    
    def _chunk_code(self, doc: Document) -> List[Document]:
        """Chunk code with language-aware splitting."""
        if not doc.page_content.strip():
            return []
        
        chunks = self.code_splitter.split_documents([doc])
        
        # Add chunk metadata
        for idx, chunk in enumerate(chunks):
            chunk.metadata.update({
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunking_strategy": "code",
            })
        
        return chunks
    
    def get_stats(self, documents: List[Document]) -> Dict[str, int]:
        """
        Get statistics about document types and chunking.
        
        Args:
            documents: List of documents to analyze
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            "total_documents": len(documents),
            "by_content_type": {},
            "by_source_type": {},
            "needs_chunking": 0,
            "no_chunking": 0,
        }
        
        for doc in documents:
            content_type = doc.metadata.get("content_type", "unknown")
            source_type = doc.metadata.get("source_type", "unknown")
            
            # Count by content type
            stats["by_content_type"][content_type] = stats["by_content_type"].get(content_type, 0) + 1
            
            # Count by source type
            stats["by_source_type"][source_type] = stats["by_source_type"].get(source_type, 0) + 1
            
            # Count chunking strategy
            strategy = self.chunking_strategies.get(content_type, self._chunk_text)
            if strategy == self._no_chunking:
                stats["no_chunking"] += 1
            else:
                stats["needs_chunking"] += 1
        
        return stats


def create_optimized_chunker(
    text_size: int = 800,
    pdf_size: int = 1200,
    code_size: int = 1000,
) -> ContentTypeChunker:
    """
    Create a chunker with optimized settings.
    
    Args:
        text_size: Chunk size for text (default: 800, increased from 200)
        pdf_size: Chunk size for PDFs (default: 1200)
        code_size: Chunk size for code (default: 1000)
        
    Returns:
        Configured ContentTypeChunker
    """
    return ContentTypeChunker(
        text_chunk_size=text_size,
        text_chunk_overlap=int(text_size * 0.125),  # ~12.5% overlap
        pdf_chunk_size=pdf_size,
        pdf_chunk_overlap=int(pdf_size * 0.125),
        code_chunk_size=code_size,
        code_chunk_overlap=int(code_size * 0.05),  # ~5% overlap for code
    )
