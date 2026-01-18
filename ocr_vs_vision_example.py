"""
Example: OCR vs Vision Models for Image Processing

This example demonstrates the difference between:
1. Traditional OCR (pytesseract) - process_images_with_vision=False
2. Vision Models (GPT-4V/Claude) - process_images_with_vision=True

Use OCR when:
- You only need text extraction
- Cost is a concern
- Fast processing is required
- Images are primarily text-based

Use Vision Models when:
- You need to understand diagrams and visual context
- Charts and graphs need interpretation
- Screenshots with complex layouts
- Technical diagrams and flowcharts
"""

import os
from dotenv import load_dotenv
from enhanced_confluence_loader import ExtendedConfluenceLoader

load_dotenv()


def compare_image_processing():
    """Compare OCR vs Vision Model processing."""
    
    print("=" * 100)
    print("IMAGE PROCESSING COMPARISON: OCR vs Vision Models")
    print("=" * 100)
    
    # ============================================================================
    # OPTION 1: Using OCR (pytesseract)
    # ============================================================================
    print("\n" + "=" * 100)
    print("OPTION 1: OCR Processing (pytesseract)")
    print("=" * 100)
    print("\nBest for: Text extraction from images")
    print("Requires: pip install pytesseract Pillow + Tesseract OCR installation")
    print("Cost: Free")
    print("Speed: Fast\n")
    
    loader_ocr = ExtendedConfluenceLoader(
        url="https://sivasaibhav.atlassian.net/wiki/",
        username="sivasai.bhav@gmail.com",
        api_key=os.getenv("CONFLUENCE_API_KEY"),
        space_key="PythonSpa",
        limit=1,
        include_attachments=True,
        process_images_with_vision=False,  # Use OCR
        ocr_languages="eng",  # English OCR
    )
    
    print("Loading with OCR...")
    try:
        documents_ocr = loader_ocr.load()
        
        # Find image documents
        image_docs = [doc for doc in documents_ocr 
                     if doc.metadata.get("content_type") == "image_ocr"]
        
        if image_docs:
            print(f"\n✓ Found {len(image_docs)} image(s) processed with OCR\n")
            for idx, doc in enumerate(image_docs, 1):
                print(f"Image {idx}: {doc.metadata.get('attachment_title', 'Unknown')}")
                print(f"OCR Language: {doc.metadata.get('ocr_languages', 'N/A')}")
                print(f"Processing: {doc.metadata.get('processing', 'N/A')}")
                print(f"Extracted Text:\n{doc.page_content[:500]}...")
                print("-" * 100)
        else:
            print("No images found in the processed pages.")
            
    except Exception as e:
        print(f"❌ OCR Processing Error: {str(e)}")
        print("Note: Make sure pytesseract and Tesseract OCR are installed.")
        print("Installation guide: https://github.com/tesseract-ocr/tesseract")
    
    # ============================================================================
    # OPTION 2: Using Vision Models (GPT-4V)
    # ============================================================================
    print("\n" + "=" * 100)
    print("OPTION 2: Vision Model Processing (GPT-4V)")
    print("=" * 100)
    print("\nBest for: Understanding diagrams, charts, and visual context")
    print("Requires: pip install langchain-openai + OpenAI API key")
    print("Cost: ~$0.01 per image (varies by size)")
    print("Speed: Slower (API calls)\n")
    
    loader_vision = ExtendedConfluenceLoader(
        url="https://sivasaibhav.atlassian.net/wiki/",
        username="sivasai.bhav@gmail.com",
        api_key=os.getenv("CONFLUENCE_API_KEY"),
        space_key="PythonSpa",
        limit=1,
        include_attachments=True,
        process_images_with_vision=True,  # Use vision models
        vision_model="gpt-4o",
    )
    
    print("Loading with GPT-4V Vision Model...")
    try:
        documents_vision = loader_vision.load()
        
        # Find image documents
        image_docs = [doc for doc in documents_vision 
                     if doc.metadata.get("content_type") == "image_analysis"]
        
        if image_docs:
            print(f"\n✓ Found {len(image_docs)} image(s) processed with Vision Model\n")
            for idx, doc in enumerate(image_docs, 1):
                print(f"Image {idx}: {doc.metadata.get('attachment_title', 'Unknown')}")
                print(f"Vision Model: {doc.metadata.get('vision_model', 'N/A')}")
                print(f"Processing: {doc.metadata.get('processing', 'N/A')}")
                print(f"Analysis:\n{doc.page_content[:500]}...")
                print("-" * 100)
        else:
            print("No images found in the processed pages.")
            
    except Exception as e:
        print(f"❌ Vision Model Processing Error: {str(e)}")
        print("Note: Make sure OPENAI_API_KEY is set in your .env file")
    
    # ============================================================================
    # COMPARISON SUMMARY
    # ============================================================================
    print("\n" + "=" * 100)
    print("COMPARISON SUMMARY")
    print("=" * 100)
    
    print("""
┌────────────────────────┬─────────────────────┬─────────────────────┐
│ Feature                │ OCR (pytesseract)   │ Vision Models       │
├────────────────────────┼─────────────────────┼─────────────────────┤
│ Text Extraction        │ ✅ Good             │ ✅ Excellent        │
│ Diagrams/Flowcharts    │ ❌ No               │ ✅ Yes              │
│ Charts/Graphs          │ ❌ No               │ ✅ Yes              │
│ Screenshots            │ ⚠️  Text only       │ ✅ Full context     │
│ Context Understanding  │ ❌ No               │ ✅ Yes              │
│ Cost                   │ Free                │ ~$0.01 per image    │
│ Speed                  │ Fast                │ Slower (API)        │
│ Installation           │ Requires Tesseract  │ API key only        │
│ Offline Support        │ ✅ Yes              │ ❌ No               │
└────────────────────────┴─────────────────────┴─────────────────────┘

Recommendation:
- Use OCR for: Simple text extraction, cost-sensitive applications
- Use Vision Models for: Technical diagrams, complex layouts, comprehensive analysis
- Use Hybrid: OCR for simple images, Vision Models for complex ones
""")


def hybrid_approach_example():
    """Example of hybrid approach - choose based on image content."""
    
    print("\n" + "=" * 100)
    print("HYBRID APPROACH: Smart Image Processing")
    print("=" * 100)
    print("\nStrategy: Use OCR for simple text images, Vision Models for complex diagrams\n")
    
    # You can customize this by:
    # 1. Processing with OCR first
    # 2. Analyzing the result
    # 3. Re-processing with Vision Model if needed
    
    print("""
Implementation Idea:
    
    def smart_process_images(image_data, filename):
        # First try OCR (fast and free)
        ocr_text = process_with_ocr(image_data)
        
        # Check if OCR was sufficient
        if is_mostly_text(ocr_text) and len(ocr_text) > 50:
            return ocr_text  # Good enough
        
        # For complex images, use vision model
        return process_with_vision_model(image_data)
    
This approach optimizes for both cost and quality!
""")


if __name__ == "__main__":
    try:
        # Run comparison
        compare_image_processing()
        
        # Show hybrid approach
        hybrid_approach_example()
        
        print("\n" + "=" * 100)
        print("✅ Comparison Complete!")
        print("=" * 100)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
