#!/usr/bin/env python3
"""
Modular Semantic Search System

This script implements a semantic search system with embedding-based initial ranking
and cross-encoder reranking. The code is organized into separate modules for better
maintainability and reusability.
"""

import numpy as np
from typing import List, Dict, Any

# Import our modular components
from config import ConfigManager
from database import MongoDBHandler
from processing import DocumentProcessor
from search import SemanticSearch
from utils import ResultWriter
from data import QUERY_LIST


class SemanticSearchPipeline:
    """Main pipeline class that orchestrates the semantic search process."""
    
    def __init__(self):
        """Initialize the pipeline with configuration and components."""
        self.config_manager = ConfigManager()
        self.mongodb = MongoDBHandler(self.config_manager.get_mongo_url())
        self.doc_processor = DocumentProcessor(self.config_manager.search_config)
        self.semantic_search = SemanticSearch(self.config_manager.search_config)
        
    def process_documents(self, jsonl_paths: List[str]) -> List[Dict[str, Any]]:
        """Process JSONL files and extract text chunks."""
        print("Processing documents...")
        chunks = self.doc_processor.process_jsonl_files(jsonl_paths)
        
        if not chunks:
            raise ValueError("No chunks were extracted from the JSONL files")
        
        print(f"Extracted {len(chunks)} chunks from documents")
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate embeddings for text chunks."""
        print("Generating embeddings...")
        documents_with_embeddings = self.semantic_search.generate_embeddings(chunks)
        
        # Store in MongoDB
        self.mongodb.insert_documents(documents_with_embeddings)
        
        return documents_with_embeddings
    
    def perform_search(self, queries: List[str], chunks: List[Dict[str, Any]], 
                      embeddings: np.ndarray) -> tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]]]:
        """Perform semantic search for all queries."""
        print("Performing semantic search...")
        initial_results, reranked_results = [], []
        
        for i, query in enumerate(queries):
            print(f"Processing query {i+1}/{len(queries)}: {query[:50]}...")
            result_initial, result_reranked = self.semantic_search.search(
                query, chunks, embeddings
            )
            initial_results.append(result_initial)
            reranked_results.append(result_reranked)
        
        return initial_results, reranked_results
    
    def save_results(self, queries: List[str], initial_results: List[List[Dict[str, Any]]], 
                    reranked_results: List[List[Dict[str, Any]]], output_dir):
        """Save search results to files."""
        ResultWriter.save_results(queries, initial_results, reranked_results, output_dir)
    
    def run(self, jsonl_paths: List[str], queries: List[str], output_dir):
        """Run the complete semantic search pipeline."""
        try:
            # Process documents
            chunks = self.process_documents(jsonl_paths)
            
            # Generate embeddings
            documents_with_embeddings = self.generate_embeddings(chunks)
            
            # Convert embeddings to numpy array for search
            document_embeddings = np.array([doc.get("embedding") for doc in documents_with_embeddings])
            
            # Perform search
            initial_results, reranked_results = self.perform_search(queries, chunks, document_embeddings)
            
            # Save results
            self.save_results(queries, initial_results, reranked_results, output_dir)
            
            print("Pipeline completed successfully!")
            
        except Exception as e:
            print(f"Error in pipeline: {e}")
            raise
        finally:
            # Clean up
            self.mongodb.close_connection()


def main():
    """Main function to run the semantic search pipeline."""
    try:
        # Initialize pipeline
        pipeline = SemanticSearchPipeline()
        
        # Configuration
        jsonl_paths = ['assets/customer.jsonl']
        output_dir = pipeline.config_manager.path_config.output_dir
        
        # Run the pipeline
        pipeline.run(jsonl_paths, QUERY_LIST, output_dir)
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main()) 