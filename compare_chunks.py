from typing import List, Dict, Any, Tuple
import json
from pathlib import Path

def normalize_text(text: str) -> str:
    """Normalize text by removing extra spaces, converting to lowercase, and handling newlines."""
    if isinstance(text, str):
        return " ".join(text.lower().replace("\n", " ").split())
    return ""

def calculate_matching_queries(before_data: List[Dict[str, Any]], predicted_data: List[Dict[str, Any]]) -> Tuple[int, int]:
    matching_count = 0
    total_queries = len(before_data)

    for query_data in before_data:
        query = query_data.get('query', '')
        before_chunks = [normalize_text(chunk['text']) for chunk in query_data.get('results', [])]

        predicted_query_data = next((item for item in predicted_data if item['question'] == query), None)
        if predicted_query_data:
            predicted_chunks = [normalize_text(predicted_query_data.get('reference_context', ''))]

            match_found = False
            for before_chunk in before_chunks:
                for predicted_chunk in predicted_chunks:
                    if predicted_chunk in before_chunk:
                        match_found = True
                        break
                if match_found:
                    break

            if match_found:
                matching_count += 1
            else:
                print(f"Query not matching: {query}")
        else:
            print(f"Warning: Query '{query}' not found in predicted data.")

    return matching_count, total_queries

def main():
    before_file = "/home/shtlp_0010/Desktop/Embedding_Reranking/search_results/reranked_results.jsonl"
    predicted_file = "/home/shtlp_0010/Desktop/Embedding_Reranking/assets/customerarticlesevalset3 (copy).jsonl"

    with open(before_file, 'r') as before_f:
        before_data = [json.loads(line) for line in before_f]
    
    with open(predicted_file, 'r') as predicted_f:
        predicted_data = [json.loads(line) for line in predicted_f] 

    matches, total = calculate_matching_queries(before_data, predicted_data)
    
    print(f"Total Queries: {total}")
    print(f"Matching Queries: {matches}")
    print(f"Percentage Match: {matches / total * 100:.2f}%")

if __name__ == '__main__':
    main()
