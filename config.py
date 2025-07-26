import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

@dataclass
class SearchConfig:
    """Configuration settings for the semantic search system."""
    batch_size: int = 32
    top_k_initial: int = 20
    top_k_rerank: int = 3
    min_chunk_length: int = 100
    embedding_model_name: str = 'thenlper/gte-base'
    cross_encoder_model_name: str = 'cross-encoder/ms-marco-TinyBERT-L-6'

@dataclass
class PathConfig:
    """Configuration for file paths."""
    data_dir: Path = Path("assets")
    output_dir: Path = Path("search_results")
    jsonl_files: list = None
    
    def __post_init__(self):
        if self.jsonl_files is None:
            self.jsonl_files = ['assets/customer.jsonl']

class ConfigManager:
    """Manages configuration and environment variables."""
    
    def __init__(self):
        load_dotenv()
        self.search_config = SearchConfig()
        self.path_config = PathConfig()
        self._validate_config()
    
    def _validate_config(self):
        """Validate that required environment variables are set."""
        mongo_url = os.getenv("MONGO_URL")
        if not mongo_url:
            raise ValueError("MongoDB URL not found in environment variables")
    
    def get_mongo_url(self) -> str:
        """Get MongoDB connection URL from environment."""
        return os.getenv("MONGO_URL") 