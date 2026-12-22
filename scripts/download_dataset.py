"""
Script to download raw ai4bharat/MSMARCO-XI dataset.
"""
import os
import sys
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.download import download_msmarco_xi

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    out_path = "data/raw/msmarco_xi.json"
    print(f"Downloading MSMARCO-XI dataset to {out_path}...")
    download_msmarco_xi(output_path=out_path, num_samples=500)
    print("Dataset download complete!")
