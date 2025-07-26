from typing import List
from langchain.text_splitter import MarkdownHeaderTextSplitter
from docling.document_converter import DocumentConverter  # type: ignore

class TextProcessor:
    """Handles text processing operations including splitting and conversion."""
    
    def __init__(self):
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3")
            ]
        )

    def split_to_chunks(self, text: str, min_length: int) -> List[str]:
        """Split text into chunks based on markdown headers with minimum length filter."""
        docs = self.markdown_splitter.split_text(text)
        return [doc.page_content.strip() for doc in docs 
                if len(doc.page_content.strip()) >= min_length]

    @staticmethod
    def convert_pdf_to_markdown(pdf_path: str) -> str:
        """Convert PDF file to markdown format."""
        return DocumentConverter().convert(pdf_path).document.export_to_markdown() 