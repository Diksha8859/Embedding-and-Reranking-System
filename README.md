# Embedding and Reranking System

## Overview

This project focuses on embedding-based search and reranking using MongoDB for storing embeddings. It processes JSONL files, extracts textual data, generates embeddings, and performs semantic search with reranking.

## Features

- Extracts and processes text from JSONL files.
- Splits documents into meaningful chunks.
- Generates embeddings using SentenceTransformers.
- Stores embeddings in MongoDB.
- Performs initial semantic search using cosine similarity.
- Re-ranks top results using a cross-encoder model.
- Saves search results to JSONL files.

## Technologies Used
- Python
- MongoDB
- SentenceTransformers
- CrossEncoder (MS Marco)
- LangChain
- tqdm
- NumPy
  
## Installation
1. Clone the repository:
   ```sh
   git clone <repository-url>
   cd <repository-folder>
   ```
2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
3. Set up MongoDB:
   - Ensure MongoDB is running.
   - Add the MongoDB connection string to `.env`:
     ```sh
     MONGO_URL=<your_mongodb_connection_string>

## Prerequisites

Ensure you have the following installed:

- Python (>= 3.8)
- Git
- Virtual Environment (`venv`)
- Required Python libraries (listed in `requirements.txt`)

### Install Dependencies

```sh
pip install -r requirements.txt
```
   
## Project Structure

```
📂 Embedding_Reranking/
├── 📂 assets/                     # Stores Raw dataset
│   ├── 📂 data.jsonl       
├── 📂 main.py                     # Source code
│── 📂Compare_chunks.py            # Query matching system
│── 📂 Search_results              # Output
│   ├── 📂 initial_ranking.jsonl
│   ├── 📂 Reranked_results.jsonl   
├── requirements.txt               # Required Python libraries
├── README.md                      # Project documentation
```
## Usage
1. Prepare your JSONL data files and specify the paths in the `jsonl_paths` list.
2. Run the script:
   ```sh
   python main.py
   ```
3. Results will be saved in the `search_results` folder.

## Results
Results are saved in:
- `search_results/initial_ranking.jsonl`
- `search_results/reranked_results.jsonl`

# Query Matching Script

## Overview
This script compares two datasets: 
1. `reranked_results.jsonl` (before data)
2. `customerarticlesevalset3.jsonl` (predicted data)

It evaluates how well the predicted query results match the reference results.

## Features
- Normalizes text by removing extra spaces, converting to lowercase, and handling newlines.
- Compares predicted query results against reference results.
- Counts matching queries and calculates the percentage match.
- Prints queries that do not match for debugging.

### Run the Script
```sh
python compare_chunks.py
```

### Output Example
```
Total Queries: 100
Matching Queries: 97
Percentage Match: 97.00%
```

## Code Explanation
- **`normalize_text(text: str) -> str`**: Cleans text for better comparison.
- **`calculate_matching_queries(before_data, predicted_data)`**: Compares chunks and counts matches.
- **`main()`**: Reads JSONL files, processes data, and prints results.
