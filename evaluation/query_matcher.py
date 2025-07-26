"""Query matching utilities for evaluation."""

from typing import List, Dict, Any, Tuple
from .text_normalizer import TextNormalizer

class QueryMatcher:
    """Handles query matching and comparison logic."""
    
    def __init__(self):
        self.normalizer = TextNormalizer()
    
    def find_matching_query(self, query: str, predicted_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Find a matching query in the predicted data.
        
        Args:
            query: Query string to search for
            predicted_data: List of predicted data dictionaries
            
        Returns:
            Matching predicted data dictionary or None
        """
        return next((item for item in predicted_data if item.get('question') == query), None)
    
    def check_chunk_match(self, before_chunks: List[str], predicted_chunks: List[str]) -> bool:
        """
        Check if any predicted chunk matches any before chunk.
        
        Args:
            before_chunks: List of normalized before chunks
            predicted_chunks: List of normalized predicted chunks
            
        Returns:
            True if a match is found, False otherwise
        """
        for before_chunk in before_chunks:
            for predicted_chunk in predicted_chunks:
                if predicted_chunk in before_chunk:
                    return True
        return False
    
    def calculate_matching_queries(self, before_data: List[Dict[str, Any]], 
                                 predicted_data: List[Dict[str, Any]]) -> Tuple[int, int]:
        """
        Calculate the number of matching queries between before and predicted data.
        
        Args:
            before_data: List of before data dictionaries
            predicted_data: List of predicted data dictionaries
            
        Returns:
            Tuple of (matching_count, total_queries)
        """
        matching_count = 0
        total_queries = len(before_data)
        
        for query_data in before_data:
            query = query_data.get('query', '')
            before_chunks = self.normalizer.normalize_chunk_list(query_data.get('results', []))
            
            predicted_query_data = self.find_matching_query(query, predicted_data)
            if predicted_query_data:
                predicted_chunks = [self.normalizer.normalize_text(
                    predicted_query_data.get('reference_context', '')
                )]
                
                if self.check_chunk_match(before_chunks, predicted_chunks):
                    matching_count += 1
                else:
                    print(f"Query not matching: {query}")
            else:
                print(f"Warning: Query '{query}' not found in predicted data.")
        
        return matching_count, total_queries 