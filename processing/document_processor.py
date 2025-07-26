import json
from typing import List, Dict, Any
from tqdm.auto import tqdm
from .text_processor import TextProcessor
from config import SearchConfig

class DocumentProcessor:
    """Handles document processing operations for JSONL files."""
    
    def __init__(self, config: SearchConfig):
        self.config = config
        self.text_processor = TextProcessor()

    def process_jsonl_files(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Process multiple JSONL files and extract chunks."""
        processed_chunks = []
        
        for path in tqdm(file_paths, desc="Processing JSONL files"):
            try:
                processed_chunks.extend(self._process_single_jsonl(path))
            except Exception as e:
                print(f"Error processing {path}: {e}")
                
        return processed_chunks

    def _process_single_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """Process a single JSONL file and extract chunks."""
        chunks = []
        with open(file_path, 'r') as file:
            for line in file:
                try:
                    document = json.loads(line)
                    if document.get("id") and document.get("reference_context", "").strip():
                        chunks.extend(self._process_document(document))
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON in {file_path}: {e}")
        return chunks

    def _process_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process a single document and split into chunks."""
        text_chunks = self.text_processor.split_to_chunks(
            document["reference_context"],
            self.config.min_chunk_length
        )
        
        return [{
            "jsonl_id": document["id"],
            "question": document.get("question", ""),
            "reference_answer": document.get("reference_answer", ""),
            "reference_context": document["reference_context"],
            "text": chunk
        } for chunk in text_chunks] 