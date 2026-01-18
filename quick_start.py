"""
Quick Start Guide: Confluence Content Processing

This guide helps you get started quickly with the enhanced Confluence loader.
"""

# ============================================================================
# STEP 1: Install Dependencies
# ============================================================================

# Install required packages
# Run in terminal:
# pip install -r requirements-confluence.txt

# ============================================================================
# STEP 2: Configure Environment
# ============================================================================

# Create a .env file with your credentials:
"""
CONFLUENCE_API_KEY=your_confluence_api_token
OPENAI_API_KEY=your_openai_key
AZURE_OPENAI_API_KEY=your_azure_openai_key
AZURE_OPENAI_ENDPOINT=your_azure_endpoint
OPENAI_API_VERSION=2024-02-01
"""

# ============================================================================
# STEP 3: Basic Usage
# ============================================================================

from enhanced_confluence_loader import ExtendedConfluenceLoader
from document_chunking import create_optimized_chunker
from langchain_chroma import Chroma
from langchain_openai import AzureOpenAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

# Initialize loader
loader = ExtendedConfluenceLoader(
    url="https://yourcompany.atlassian.net/wiki/",
    username="your.email@company.com",
    api_key=os.getenv("CONFLUENCE_API_KEY"),
    space_key="YourSpace",  # Your Confluence space key
    limit=5,  # Start with 5 pages for testing
    include_attachments=True,
    process_images_with_vision=True,
    vision_model="gpt-4o",
)

print("Loading documents...")
documents = loader.load()

print(f"✓ Loaded {len(documents)} documents")
print(f"  Statistics: {loader.get_stats()}")

# Apply intelligent chunking
print("\nApplying chunking...")
chunker = create_optimized_chunker()
chunked_documents = chunker.chunk_documents(documents)

print(f"✓ Created {len(chunked_documents)} chunks")

# Store in vector database
print("\nStoring in vector database...")
embeddings = AzureOpenAIEmbeddings(model="text-embedding-3-small")
vector_store = Chroma(
    collection_name="confluence_kb",
    embedding_function=embeddings,
)
vector_store.add_documents(chunked_documents)

print(f"✓ Stored in Chroma")

# Query the knowledge base
print("\n" + "=" * 80)
print("QUERYING KNOWLEDGE BASE")
print("=" * 80)

query = "How do I configure the system?"
print(f"\nQuery: '{query}'")

results = vector_store.similarity_search(query, k=3)

for idx, doc in enumerate(results, 1):
    print(f"\n[{idx}] {doc.metadata.get('content_type', 'unknown')}")
    print(f"    Source: {doc.metadata.get('title', 'N/A')}")
    print(f"    Content: {doc.page_content[:200]}...")

print("\n✅ Success! Your Confluence knowledge base is ready.")

# ============================================================================
# STEP 4: Customize (Optional)
# ============================================================================

# Example: Disable attachment processing for faster loading
loader_no_attachments = ExtendedConfluenceLoader(
    url="https://yourcompany.atlassian.net/wiki/",
    username="your.email@company.com",
    api_key=os.getenv("CONFLUENCE_API_KEY"),
    space_key="YourSpace",
    include_attachments=False,  # Disable attachments
)

# Example: Use Claude instead of GPT-4V
loader_claude = ExtendedConfluenceLoader(
    url="https://yourcompany.atlassian.net/wiki/",
    username="your.email@company.com",
    api_key=os.getenv("CONFLUENCE_API_KEY"),
    space_key="YourSpace",
    vision_model="claude-3-5-sonnet-20241022",  # Use Claude
)

# Example: Custom chunking sizes
from document_chunking import ContentTypeChunker

custom_chunker = ContentTypeChunker(
    text_chunk_size=1000,      # Larger chunks
    text_chunk_overlap=150,
    pdf_chunk_size=1500,
    code_chunk_size=800,
)

# Example: Load specific pages only
loader_specific = ExtendedConfluenceLoader(
    url="https://yourcompany.atlassian.net/wiki/",
    username="your.email@company.com",
    api_key=os.getenv("CONFLUENCE_API_KEY"),
    page_ids=["123456", "789012"],  # Specific page IDs
)

# ============================================================================
# TROUBLESHOOTING
# ============================================================================

"""
Common Issues:

1. "No module named 'pymupdf'"
   Solution: pip install pymupdf

2. "No module named 'langchain_openai'"
   Solution: pip install langchain-openai

3. "No module named 'pandas'"
   Solution: pip install pandas openpyxl

4. Vision model errors
   Solution: Check OPENAI_API_KEY or ANTHROPIC_API_KEY is set

5. Attachments not processing
   Solution: Verify include_attachments=True and check attachment permissions

6. Large attachments skipped
   Solution: Increase max_attachment_size_mb parameter
"""
