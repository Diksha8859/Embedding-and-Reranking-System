"""Result reporting utilities for evaluation."""

from typing import Tuple

class ResultReporter:
    """Handles reporting and formatting of evaluation results."""
    
    @staticmethod
    def format_percentage(matches: int, total: int) -> float:
        """
        Calculate and format the percentage of matches.
        
        Args:
            matches: Number of matching queries
            total: Total number of queries
            
        Returns:
            Percentage as a float
        """
        if total == 0:
            return 0.0
        return (matches / total) * 100
    
    @staticmethod
    def print_results(matches: int, total: int) -> None:
        """
        Print formatted evaluation results.
        
        Args:
            matches: Number of matching queries
            total: Total number of queries
        """
        percentage = ResultReporter.format_percentage(matches, total)
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Total Queries: {total}")
        print(f"Matching Queries: {matches}")
        print(f"Percentage Match: {percentage:.2f}%")
        print("="*50)
    
    @staticmethod
    def print_detailed_results(matches: int, total: int, 
                             before_file: str, predicted_file: str) -> None:
        """
        Print detailed evaluation results with file information.
        
        Args:
            matches: Number of matching queries
            total: Total number of queries
            before_file: Path to the before data file
            predicted_file: Path to the predicted data file
        """
        percentage = ResultReporter.format_percentage(matches, total)
        
        print("\n" + "="*60)
        print("DETAILED EVALUATION RESULTS")
        print("="*60)
        print(f"Before Data File: {before_file}")
        print(f"Predicted Data File: {predicted_file}")
        print(f"Total Queries Evaluated: {total}")
        print(f"Successfully Matched Queries: {matches}")
        print(f"Failed Matches: {total - matches}")
        print(f"Success Rate: {percentage:.2f}%")
        print("="*60) 