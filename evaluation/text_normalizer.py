"""Text normalization utilities for evaluation."""

from typing import Union

class TextNormalizer:
    """Handles text normalization for comparison operations."""
    
    @staticmethod
    def normalize_text(text: Union[str, None]) -> str:
        """
        Normalize text by removing extra spaces, converting to lowercase, and handling newlines.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text string
        """
        if isinstance(text, str):
            return " ".join(text.lower().replace("\n", " ").split())
        return ""
    
    @staticmethod
    def normalize_chunk_list(chunks: list) -> list:
        """
        Normalize a list of text chunks.
        
        Args:
            chunks: List of dictionaries containing 'text' keys
            
        Returns:
            List of normalized text strings
        """
        return [TextNormalizer.normalize_text(chunk.get('text', '')) for chunk in chunks] 