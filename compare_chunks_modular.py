#!/usr/bin/env python3
"""
Modular Chunk Comparison System

This script compares search results with predicted data to evaluate the quality
of semantic search results. The code is organized into separate modules for better
maintainability and reusability.
"""

from pathlib import Path
from typing import List, Dict, Any

# Import our modular evaluation components
from evaluation import DataLoader, QueryMatcher, ResultReporter


class ChunkComparisonPipeline:
    """Main pipeline class that orchestrates the chunk comparison process."""
    
    def __init__(self):
        """Initialize the pipeline with evaluation components."""
        self.data_loader = DataLoader()
        self.query_matcher = QueryMatcher()
        self.result_reporter = ResultReporter()
    
    def load_data(self, before_file: str, predicted_file: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Load evaluation data from files.
        
        Args:
            before_file: Path to the before data file
            predicted_file: Path to the predicted data file
            
        Returns:
            Tuple of (before_data, predicted_data)
        """
        return self.data_loader.load_evaluation_data(before_file, predicted_file)
    
    def evaluate_matches(self, before_data: List[Dict[str, Any]], 
                        predicted_data: List[Dict[str, Any]]) -> tuple[int, int]:
        """
        Evaluate matches between before and predicted data.
        
        Args:
            before_data: List of before data dictionaries
            predicted_data: List of predicted data dictionaries
            
        Returns:
            Tuple of (matching_count, total_queries)
        """
        return self.query_matcher.calculate_matching_queries(before_data, predicted_data)
    
    def report_results(self, matches: int, total: int, 
                      before_file: str, predicted_file: str, detailed: bool = True) -> None:
        """
        Report evaluation results.
        
        Args:
            matches: Number of matching queries
            total: Total number of queries
            before_file: Path to the before data file
            predicted_file: Path to the predicted data file
            detailed: Whether to print detailed results
        """
        if detailed:
            self.result_reporter.print_detailed_results(matches, total, before_file, predicted_file)
        else:
            self.result_reporter.print_results(matches, total)
    
    def run(self, before_file: str, predicted_file: str, detailed: bool = True) -> tuple[int, int]:
        """
        Run the complete chunk comparison pipeline.
        
        Args:
            before_file: Path to the before data file
            predicted_file: Path to the predicted data file
            detailed: Whether to print detailed results
            
        Returns:
            Tuple of (matching_count, total_queries)
        """
        try:
            # Load data
            before_data, predicted_data = self.load_data(before_file, predicted_file)
            
            # Evaluate matches
            matches, total = self.evaluate_matches(before_data, predicted_data)
            
            # Report results
            self.report_results(matches, total, before_file, predicted_file, detailed)
            
            return matches, total
            
        except Exception as e:
            print(f"Error in evaluation pipeline: {e}")
            raise


def main():
    """Main function to run the chunk comparison pipeline."""
    try:
        # Initialize pipeline
        pipeline = ChunkComparisonPipeline()
        
        # Configuration
        before_file = "search_results/reranked_results.jsonl"
        predicted_file = "assets/customer.jsonl"
        
        # Validate file paths
        if not Path(before_file).exists():
            print(f"Error: Before file not found: {before_file}")
            return 1
        
        if not Path(predicted_file).exists():
            print(f"Error: Predicted file not found: {predicted_file}")
            return 1
        
        # Run the pipeline
        matches, total = pipeline.run(before_file, predicted_file, detailed=True)
        
        # Return success/failure based on results
        if total == 0:
            print("Warning: No queries were evaluated.")
            return 0
        
        success_rate = (matches / total) * 100
        print(f"\nEvaluation completed with {success_rate:.2f}% success rate.")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == '__main__':
    exit(main()) 