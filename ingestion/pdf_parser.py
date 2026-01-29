from pypdf import PdfReader
import logging

logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_path: str):
    """
    Extracts text from a PDF file page by page.
    Returns a list of dicts: {"page": int, "text": str}
    """
    try:
        reader = PdfReader(pdf_path)
        pages_content = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages_content.append({
                    "page": i + 1,
                    "text": text.strip()
                })
        return pages_content
    except Exception as e:
        logger.error(f"Error parsing PDF {pdf_path}: {e}")
        return []
