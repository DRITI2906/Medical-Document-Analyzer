import uuid

def chunk_pages(pages_content, max_chars_per_chunk=4000):
    """
    Chunks page-wise text. If a page is larger than max_chars_per_chunk, 
    it splits it into multiple chunks while preserving page metadata.
    """
    chunks = []
    for page_data in pages_content:
        page_num = page_data["page"]
        text = page_data["text"]
        
        if len(text) <= max_chars_per_chunk:
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "page": page_num,
                "text": text
            })
        else:
            # Simple character-based splitting if page is too large
            # In a real app, use a more sophisticated splitter like LangChain's
            start = 0
            while start < len(text):
                end = start + max_chars_per_chunk
                chunk_text = text[start:end]
                chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "page": page_num,
                    "text": chunk_text.strip()
                })
                start = end
                
    return chunks
