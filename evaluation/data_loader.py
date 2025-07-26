"""Data loading utilities for evaluation."""

import json
from typing import List, Dict, Any
from pathlib import Path

class DataLoader:
    """Handles loading and parsing of JSONL files for evaluation."""
    
    @staticmethod
    def load_jsonl_file(file_path: str) -> List[Dict[str, Any]]:
        """
        Load and parse a JSONL file.
        
        Args:
            file_path: Path to the JSONL file
            
        Returns:
            List of parsed JSON objects
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            json.JSONDecodeError: If the file contains invalid JSON
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        data = []
        with open(file_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                try:
                    data.append(json.loads(line.strip()))
                except json.JSONDecodeError as e:
                    print(f"Warning: Invalid JSON on line {line_num}: {e}")
                    continue
        
        return data
    
    @staticmethod
    def load_evaluation_data(before_file: str, predicted_file: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Load both before and predicted data files.
        
        Args:
            before_file: Path to the before data file
            predicted_file: Path to the predicted data file
            
        Returns:
            Tuple of (before_data, predicted_data)
        """
        print(f"Loading before data from: {before_file}")
        before_data = DataLoader.load_jsonl_file(before_file)
        
        print(f"Loading predicted data from: {predicted_file}")
        predicted_data = DataLoader.load_jsonl_file(predicted_file)
        
        print(f"Loaded {len(before_data)} before records and {len(predicted_data)} predicted records")
        
        return before_data, predicted_data 