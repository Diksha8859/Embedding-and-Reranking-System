from typing import List, Dict, Any
from pymongo import MongoClient

class MongoDBHandler:
    """Handles all MongoDB operations for the embedding database."""
    
    def __init__(self, mongo_url: str):
        self.client = self._initialize_client(mongo_url)
        self.collection = self.client["embedding_database"]["embeddings"]

    def _initialize_client(self, mongo_url: str) -> MongoClient:
        """Initialize MongoDB client with proper configuration."""
        return MongoClient(
            mongo_url,
            tls=True,
            tlsAllowInvalidCertificates=True,
            serverSelectionTimeoutMS=30000
        )

    def insert_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Insert multiple documents into the MongoDB collection."""
        if documents:
            try:
                self.collection.insert_many(documents)
                print(f"Successfully inserted {len(documents)} documents")
            except Exception as e:
                print(f"Error inserting documents into MongoDB: {e}")

    def fetch_all_documents(self) -> List[Dict[str, Any]]:
        """Fetch all documents from the MongoDB collection."""
        return list(self.collection.find({}, {"_id": 0}))

    def close_connection(self):
        """Close the MongoDB connection."""
        if self.client:
            self.client.close() 