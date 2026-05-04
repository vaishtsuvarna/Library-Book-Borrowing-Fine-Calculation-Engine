import os
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def save_csv(df: pd.DataFrame, output_dir: str, filename: str) -> str:
    """Saves a DataFrame as CSV to output_dir/filename. Returns the full path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)
    logger.info(f"Saved {filename} ({len(df)} rows) - {path}")
    return path

def save_reports(fine_report: pd.DataFrame, book_summary: pd.DataFrame, output_dir: str = "output") -> dict:
    """Saves both output CSVs and returns a dict of {name: path}."""
    paths = {
        "fine_report": save_csv(fine_report, output_dir, "fine_report.csv"),
        "book_usage_summary": save_csv(book_summary, output_dir, "book_usage_summary.csv"),
    }
    return paths