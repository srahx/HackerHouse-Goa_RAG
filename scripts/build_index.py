"""
Script to build vector and BM25 search indexes from ingested dataset.
"""
import os
import sys
import json
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.download import download_msmarco_xi
from ingestion.indexer import DatasetIndexer

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    dataset_file = "data/raw/msmarco_xi.json"
    
    if not os.path.exists(dataset_file):
        print(f"Dataset file {dataset_file} not found. Running dataset download...")
        docs = download_msmarco_xi(dataset_file, num_samples=500)
    else:
        with open(dataset_file, "r", encoding="utf-8") as f:
            docs = json.load(f)

    print(f"Building vector and BM25 indexes for {len(docs)} documents...")
    indexer = DatasetIndexer(
        vector_db_path="data/indexes/vector_index",
        bm25_index_path="data/indexes/bm25_index.pkl"
    )
    indexer.build_indexes(docs, strategy="semantic")
    print("Indexing completed successfully!")
