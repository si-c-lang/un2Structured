"""
Comprehensive Example: Confluence Content Processing with Attachments

This example demonstrates:
1. Loading Confluence pages with the ExtendedConfluenceLoader
2. Processing attachments (PDFs, images, Excel files)
3. Extracting tables and creating row-level documents
4. Using vision models for image understanding
5. Optimized chunking based on content type
6. Storing in vector database (Chroma)
7. Querying the knowledge base

Usage:
    python confluence_processing_example.py
"""

import os
from dotenv import load_dotenv, find_dotenv
from enhanced_confluence_loader import ExtendedConfluenceLoader
from document_chunking import create_optimized_chunker
from langchain_chroma import Chroma
from langchain_openai import AzureOpenAIEmbeddings

# Load environment variables
_ = load_dotenv(find_dotenv())


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 100)
    print(f"  {title}")
    print("=" * 100)


def print_document_summary(doc, idx: int):
    """Print a summary of a document."""
    content_type = doc.metadata.get("content_type", "unknown")
    source_type = doc.metadata.get("source_type", "unknown")
    title = doc.metadata.get("title", "N/A")
    
    print(f"\n[{idx}] {content_type.upper()} (source: {source_type})")
    
    # Specific metadata based on type
    if content_type == "table_row":
        print(f"    Table #{doc.metadata.get('table_index', 'N/A')}, Row #{doc.metadata.get('row_number', 'N/A')}")
        print(f"    Headers: {', '.join(doc.metadata.get('table_headers', []))}")
    elif content_type == "image_analysis":
        print(f"    Image: {doc.metadata.get('attachment_title', 'N/A')}")
        print(f"    Vision Model: {doc.metadata.get('vision_model', 'N/A')}")
    elif content_type == "pdf_page":
        print(f"    PDF: {doc.metadata.get('attachment_title', 'N/A')}")
        print(f"    Page: {doc.metadata.get('pdf_page_number', 'N/A')}/{doc.metadata.get('pdf_total_pages', 'N/A')}")
    elif content_type in ["spreadsheet_table", "spreadsheet_row"]:
        print(f"    File: {doc.metadata.get('attachment_title', 'N/A')}")
        print(f"    Sheet: {doc.metadata.get('sheet_name', 'N/A')}")
    
    print(f"    Page Title: {title}")
    
    # Content preview
    content = doc.page_content
    preview_length = 200
    if len(content) <= preview_length:
        print(f"    Content: {content}")
    else:
        print(f"    Content: {content[:preview_length]}...")
    
    print("-" * 100)


def main():
    """Main execution function."""
    
    print_section("CONFLUENCE CONTENT PROCESSING WITH ATTACHMENTS")
    
    # ============================================================================
    # STEP 1: Initialize the Enhanced Confluence Loader
    # ============================================================================
    print_section("Step 1: Initialize Enhanced Confluence Loader")
    
    loader = ExtendedConfluenceLoader(
        url="https://sivasaibhav.atlassian.net/wiki/",
        username="sivasai.bhav@gmail.com",
        api_key=os.getenv("CONFLUENCE_API_KEY"),
       # space_key="PythonSpa",
        page_ids=["458758"],
        include_attachments=True,  # Enable attachment processing
        keep_markdown_format=True,  # Preserve table formatting
        limit=5,  # Process first 5 pages
        process_images_with_vision=True,  # Use GPT-4V for images
        vision_model="gpt-4o",  # or "claude-3-5-sonnet"
        max_attachment_size_mb=50,  # Skip attachments larger than 50MB
        enable_attachment_processing=True,
    )
    
    print("✓ Loader configured")
    print(f"  - URL: https://sivasaibhav.atlassian.net/wiki/")
    print(f"  - Space: PythonSpa")
    print(f"  - Attachments: Enabled")
    print(f"  - Vision Model: gpt-4o")
    
    # ============================================================================
    # STEP 2: Load and Process Documents
    # ============================================================================
    print_section("Step 2: Load Documents (Pages + Attachments)")
    
    print("Loading documents... This may take a while for pages with many attachments.")
    documents = loader.load()
    
    print(f"\n✓ Loaded {len(documents)} documents")
    
    # Display statistics
    stats = loader.get_stats()
    print(f"\nProcessing Statistics:")
    print(f"  - Pages processed: {stats['pages_processed']}")
    print(f"  - Tables extracted: {stats['tables_extracted']}")
    print(f"  - Table rows created: {stats['table_rows_created']}")
    print(f"  - Attachments processed: {stats['attachments_processed']}")
    print(f"  - Attachments skipped: {stats['attachments_skipped']}")
    
    # ============================================================================
    # STEP 3: Analyze Document Types
    # ============================================================================
    print_section("Step 3: Analyze Document Types")
    
    content_types = {}
    source_types = {}
    
    for doc in documents:
        content_type = doc.metadata.get("content_type", "unknown")
        source_type = doc.metadata.get("source_type", "unknown")
        content_types[content_type] = content_types.get(content_type, 0) + 1
        source_types[source_type] = source_types.get(source_type, 0) + 1
    
    print("\nDocuments by Content Type:")
    for content_type, count in sorted(content_types.items()):
        print(f"  - {content_type}: {count}")
    
    print("\nDocuments by Source Type:")
    for source_type, count in sorted(source_types.items()):
        print(f"  - {source_type}: {count}")
    
    # ============================================================================
    # STEP 4: Display Sample Documents
    # ============================================================================
    print_section("Step 4: Sample Documents")
    
    # Show examples of different document types
    sample_types = ["text_only", "table_row", "image_analysis", "image_ocr", "pdf_page", "spreadsheet_row"]
    
    for sample_type in sample_types:
        samples = [doc for doc in documents if doc.metadata.get("content_type") == sample_type]
        if samples:
            print(f"\n--- Example: {sample_type.upper()} ---")
            print_document_summary(samples[0], 1)
    
    # ============================================================================
    # STEP 5: Apply Optimized Chunking
    # ============================================================================
    print_section("Step 5: Apply Content-Type-Specific Chunking")
    
    chunker = create_optimized_chunker(
        text_size=300,   # Increased from 200 for better semantic coherence
        pdf_size=500,   # Larger chunks for PDFs
        code_size=1000,  # Code-specific size
    )
    
    # Get chunking statistics before processing
    chunking_stats = chunker.get_stats(documents)
    print(f"\nChunking Strategy:")
    print(f"  - Total documents: {chunking_stats['total_documents']}")
    print(f"  - Documents needing chunking: {chunking_stats['needs_chunking']}")
    print(f"  - Documents kept as-is: {chunking_stats['no_chunking']}")
    
    print("\nApplying chunking...")
    chunked_documents = chunker.chunk_documents(documents)
    
    print(f"✓ Chunking complete")
    print(f"  - Original documents: {len(documents)}")
    print(f"  - After chunking: {len(chunked_documents)}")
    print(f"  - Expansion ratio: {len(chunked_documents) / len(documents):.2f}x")
    
    # ============================================================================
    # STEP 6: Store in Vector Database
    # ============================================================================
    print_section("Step 6: Store in Vector Database (Chroma)")
    
    # Initialize embeddings
    print("Initializing embeddings model...")
    embeddings = AzureOpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create vector store
    print("Creating vector store...")
    vector_store = Chroma(
        collection_name="confluence_knowledge_base",
        embedding_function=embeddings,
    )
    
    # Add documents
    print(f"Adding {len(chunked_documents)} documents to vector store...")
    document_ids = vector_store.add_documents(chunked_documents)
    
    print(f"✓ Successfully stored {len(document_ids)} documents")
    print(f"  - Collection: confluence_knowledge_base")
    print(f"  - Total documents in DB: {vector_store._collection.count()}")
    
    # ============================================================================
    # STEP 7: Query the Knowledge Base
    # ============================================================================
    print_section("Step 7: Query the Knowledge Base")
    
    # Example queries
    queries = [
        "How do I install matplotlib?",
        "What are the requirements for the project?",
        "Show me information from tables",
        "What do the images show?",
    ]
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 100)
        
        results = vector_store.similarity_search(query, k=3)
        
        if not results:
            print("  No results found")
            continue
        
        for idx, doc in enumerate(results, 1):
            content_type = doc.metadata.get("content_type", "unknown")
            title = doc.metadata.get("title", "N/A")
            
            print(f"\n  [{idx}] {content_type} from: {title}")
            
            # Show specific metadata
            if content_type == "table_row":
                headers = doc.metadata.get("table_headers", [])
                print(f"      Table headers: {', '.join(headers) if headers else 'N/A'}")
            elif content_type == "image_analysis":
                filename = doc.metadata.get("attachment_title", "N/A")
                print(f"      Image: {filename}")
            
            # Content preview
            content = doc.page_content
            preview_length = 150
            if len(content) <= preview_length:
                print(f"      Content: {content}")
            else:
                print(f"      Content: {content[:preview_length]}...")
    
    # ============================================================================
    # STEP 8: Summary and Recommendations
    # ============================================================================
    print_section("Step 8: Summary and Recommendations")
    
    print("\n✅ Processing Complete!")
    print("\nKey Achievements:")
    print(f"  ✓ Processed {stats['pages_processed']} Confluence pages")
    print(f"  ✓ Extracted {stats['tables_extracted']} tables with {stats['table_rows_created']} rows")
    print(f"  ✓ Processed {stats['attachments_processed']} attachments")
    print(f"  ✓ Created {len(chunked_documents)} searchable document chunks")
    print(f"  ✓ Stored in vector database for semantic search")
    
    print("\n📋 Best Practices Applied:")
    print("  ✓ Hybrid approach: ConfluenceLoader + REST API for attachments")
    print("  ✓ Multimodal processing: GPT-4V/Claude for images")
    print("  ✓ Intelligent chunking: Content-type-specific strategies")
    print("  ✓ Structured data: Table rows as individual documents")
    print("  ✓ Rich metadata: Cross-referencing and context preservation")
    
    print("\n🚀 Next Steps:")
    print("  1. Fine-tune chunking sizes based on your use case")
    print("  2. Experiment with different vision models (GPT-4V vs Claude)")
    print("  3. Add filters for specific page IDs or spaces")
    print("  4. Implement incremental updates for changed pages")
    print("  5. Add LLM-powered table summarization")
    print("  6. Set up monitoring for attachment processing errors")
    
    print("\n" + "=" * 100)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
