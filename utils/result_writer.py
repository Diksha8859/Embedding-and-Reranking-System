import json
from typing import List, Dict, Any
from pathlib import Path

class ResultWriter:
    """Handles writing search results to files."""
    
    @staticmethod
    def save_results(queries: List[str], 
                    initial_results: List[List[Dict[str, Any]]], 
                    reranked_results: List[List[Dict[str, Any]]], 
                    output_dir: Path) -> None:
        """Save search results to JSONL files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / 'initial_ranking.jsonl', 'w') as f1, \
             open(output_dir / 'reranked_results.jsonl', 'w') as f2:
            for query, initial, reranked in zip(queries, initial_results, reranked_results):
                json.dump({"query": query, "results": initial}, f1)
                f1.write('\n')
                json.dump({"query": query, "results": reranked}, f2)
                f2.write('\n')
        
        print(f"Results saved to {output_dir}") 