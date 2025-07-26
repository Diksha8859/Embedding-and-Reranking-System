# Modular Embedding and Reranking System

## Overview

This project implements a comprehensive semantic search system with embedding-based initial ranking and cross-encoder reranking. The codebase has been refactored into a modular architecture for improved maintainability, reusability, and organization.

## Features

### Semantic Search System
- Extracts and processes text from JSONL files
- Splits documents into meaningful chunks using markdown headers
- Generates embeddings using SentenceTransformers
- Stores embeddings in MongoDB with proper connection management
- Performs initial semantic search using cosine similarity
- Re-ranks top results using a cross-encoder model
- Saves search results to JSONL files
- Comprehensive error handling and progress tracking

### Evaluation System
- Compares search results with ground truth data
- Text normalization for consistent comparison
- Query matching with detailed logging
- Professional result reporting with statistics
- Modular evaluation pipeline

## Technologies Used
- Python 3.8+
- MongoDB
- SentenceTransformers
- CrossEncoder (MS Marco)
- LangChain
- tqdm
- NumPy
- python-dotenv
- docling

## Installation

1. Clone the repository:
   ```sh
   git clone <repository-url>
   cd Embedding_Reranking
   ```

2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   Create a `.env` file in the project root:
   ```sh
   MONGO_URL=<your_mongodb_connection_string>
   ```

## Project Structure

```
📂 Embedding_Reranking/
├── 📂 assets/                     # Raw dataset
│   └── 📄 customer.jsonl
├── 📂 data/                       # Data management
│   ├── 📄 __init__.py
│   └── 📄 queries.py             # Query list management
├── 📂 database/                   # Database operations
│   ├── 📄 __init__.py
│   └── 📄 mongodb_handler.py     # MongoDB operations
├── 📂 processing/                 # Text processing
│   ├── 📄 __init__.py
│   ├── 📄 text_processor.py      # Text processing utilities
│   └── 📄 document_processor.py  # Document processing logic
├── 📂 search/                     # Search engine
│   ├── 📄 __init__.py
│   └── 📄 semantic_search.py     # Semantic search implementation
├── 📂 utils/                      # Utilities
│   ├── 📄 __init__.py
│   └── 📄 result_writer.py       # Result writing utilities
├── 📂 evaluation/                 # Evaluation system
│   ├── 📄 __init__.py
│   ├── 📄 text_normalizer.py     # Text normalization
│   ├── 📄 query_matcher.py       # Query matching logic
│   ├── 📄 data_loader.py         # Data loading utilities
│   └── 📄 result_reporter.py     # Result reporting
├── 📂 search_results/             # Output directory
│   ├── 📄 initial_ranking.jsonl
│   └── 📄 reranked_results.jsonl
├── 📄 config.py                   # Configuration management
├── 📄 main_refactored.py         # Modular main script
├── 📄 compare_chunks_modular.py  # Modular evaluation script
├── 📄 requirements.txt            # Required Python libraries
└── 📄 README.md                  # Project documentation
```

## Usage

### Running the Semantic Search System

```sh
python main_refactored.py
```

This will:
1. Process JSONL files and extract text chunks
2. Generate embeddings using the specified model
3. Store embeddings in MongoDB
4. Perform semantic search with initial ranking
5. Re-rank results using cross-encoder
6. Save results to `search_results/` directory

### Running the Evaluation System

```sh
python compare_chunks_modular.py
```

This will:
1. Load search results and ground truth data
2. Normalize text for comparison
3. Match queries between datasets
4. Calculate success rate and statistics
5. Generate detailed evaluation report

## Configuration

The system uses a centralized configuration system in `config.py`:

### Search Configuration
- `batch_size`: Number of documents to process in each batch
- `top_k_initial`: Number of initial results to retrieve
- `top_k_rerank`: Number of results to re-rank
- `min_chunk_length`: Minimum length for text chunks
- `embedding_model_name`: SentenceTransformer model to use
- `cross_encoder_model_name`: Cross-encoder model for re-ranking

### Path Configuration
- `data_dir`: Directory containing input data
- `output_dir`: Directory for saving results
- `jsonl_files`: List of JSONL files to process

## Key Improvements

### 1. Modular Architecture
- **Separation of Concerns**: Each module has a specific responsibility
- **Reusability**: Components can be easily reused in other projects
- **Maintainability**: Changes to one module don't affect others

### 2. Configuration Management
- Centralized configuration with environment variable validation
- Easy to modify settings without touching core logic
- Proper error handling for missing configuration

### 3. Database Layer
- Dedicated MongoDB handler with proper connection management
- Automatic cleanup of database connections
- Better error handling and retry logic

### 4. Processing Pipeline
- Separate text and document processing modules
- Batch processing for better performance
- Progress tracking with tqdm

### 5. Search Engine
- Optimized semantic search with embedding and cross-encoder
- Better memory management
- Improved scoring and ranking algorithms

### 6. Evaluation System
- Dedicated evaluation pipeline with modular components
- Text normalization for consistent comparison
- Professional result reporting
- Detailed logging for debugging

## Benefits of the Modular Approach

1. **Testability**: Each module can be tested independently
2. **Scalability**: Easy to add new features or modify existing ones
3. **Debugging**: Issues can be isolated to specific modules
4. **Documentation**: Each module has clear documentation
5. **Code Reuse**: Modules can be used in other projects

## Performance Optimizations

1. **Batch Processing**: Embeddings are generated in batches
2. **Memory Management**: Proper cleanup of database connections
3. **Efficient Search**: Optimized vector operations for search
4. **Progress Tracking**: Visual feedback for long operations

## Error Handling

- Comprehensive exception handling at each stage
- Proper cleanup of resources (database connections)
- Informative error messages with file paths
- Graceful degradation when possible

## Example Output

### Search Results
Results are saved in:
- `search_results/initial_ranking.jsonl`
- `search_results/reranked_results.jsonl`

### Evaluation Results
```
============================================================
DETAILED EVALUATION RESULTS
============================================================
Before Data File: search_results/reranked_results.jsonl
Predicted Data File: assets/customer.jsonl
Total Queries Evaluated: 100
Successfully Matched Queries: 85
Failed Matches: 15
Success Rate: 85.00%
============================================================
```

## Future Enhancements

The modular structure makes it easy to add:
- New embedding models
- Different database backends
- Additional search algorithms
- Custom output formats
- Web API interface
- Real-time search capabilities
- Additional evaluation metrics
- Batch processing capabilities

## Troubleshooting

### Common Issues

1. **MongoDB Connection Error**: Ensure MongoDB is running and the connection string is correct
2. **Missing Dependencies**: Run `pip install -r requirements.txt`
3. **File Not Found**: Check that input files exist in the specified paths
4. **Memory Issues**: Reduce batch size in configuration

### Environment Setup

1. Create a virtual environment:
   ```sh
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

3. Set up environment variables in `.env`:
   ```
   MONGO_URL=mongodb://localhost:27017/
   ```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.
