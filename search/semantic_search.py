import numpy as np
from typing import List, Dict, Any, Tuple
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import SearchConfig

class SemanticSearch:
    """Handles semantic search operations using embedding and cross-encoder models."""
    
    def __init__(self, config: SearchConfig):
        self.config = config
        self.embedding_model = SentenceTransformer(config.embedding_model_name)
        self.cross_encoder = CrossEncoder(config.cross_encoder_model_name)

    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate embeddings for text chunks in batches."""
        documents_with_embeddings = []
        
        for i in tqdm(range(0, len(chunks), self.config.batch_size), desc="Generating embeddings"):
            batch = chunks[i:i + self.config.batch_size]
            batch_embeddings = self.embedding_model.encode(
                [chunk["text"] for chunk in batch],
                convert_to_tensor=False
            ).tolist()
            
            for chunk, embedding in zip(batch, batch_embeddings):
                chunk_with_embedding = chunk.copy()
                chunk_with_embedding["embedding"] = embedding
                documents_with_embeddings.append(chunk_with_embedding)
                
        return documents_with_embeddings

    def search(self, query: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Perform semantic search with initial ranking and reranking."""
        if not chunks or embeddings.size == 0:
            return [], []

        # Generate query embedding
        query_embedding = self._normalize_embedding(
            self.embedding_model.encode(query.strip(), convert_to_tensor=False)
        )
        normalized_embeddings = self._normalize_embeddings(embeddings)

        # Initial ranking
        initial_scores = np.dot(normalized_embeddings, query_embedding)
        top_k_indices = np.argsort(initial_scores)[::-1][:self.config.top_k_initial]
        
        if len(top_k_indices) == 0:
            return [], []

        top_chunks = [chunks[i] for i in top_k_indices if i < len(chunks)]
        if not top_chunks:
            return [], []

        # Reranking with cross-encoder
        rerank_pairs = [(query, chunk["text"]) for chunk in top_chunks]
        rerank_scores = self.cross_encoder.predict(rerank_pairs)

        # Prepare results
        initial_results = self._prepare_results_with_rank(
            [chunks[i] for i in top_k_indices[:self.config.top_k_rerank]],
            initial_scores[top_k_indices[:self.config.top_k_rerank]],
            top_k_indices[:self.config.top_k_rerank]
        )

        reranked_indices = np.argsort(rerank_scores)[::-1][:self.config.top_k_rerank]
        reranked_results = self._prepare_results_with_rank(
            [top_chunks[i] for i in reranked_indices],
            rerank_scores[reranked_indices],
            reranked_indices
        )

        return initial_results[:5], reranked_results[:5]

    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        """Normalize a single embedding vector."""
        return embedding / np.linalg.norm(embedding)

    @staticmethod
    def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        """Normalize embedding matrix."""
        embeddings = embeddings.astype(np.float32)
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    @staticmethod
    def _prepare_results_with_rank(chunks: List[Dict[str, Any]], 
                                   scores: np.ndarray,
                                   indices: List[int]) -> List[Dict[str, Any]]:
        """Prepare search results with ranking information."""
        return [{
            "rank": rank + 1,  
            "text": chunk["text"],
            "score": float(score)
        } for rank, (chunk, score) in enumerate(zip(chunks, scores))] 