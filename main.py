import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from loader import load_books, load_records
from validator import validate_books, validate_records
from fine_calculator import calculate_fines, build_fine_report, build_book_usage_summary
from reporter import save_reports

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
     handlers=[
        logging.FileHandler("loggings.log")
    ]
)
logger = logging.getLogger("main")


def run(
    books_path: str = "data/books.csv",
    records_path: str = "data/borrow_records.csv",
    output_dir: str = "output",
) -> dict:
    logger.info("Library Fine Calculation Engine started")
    print("Library Fine Calculation Engine started\n")

    #load
    logger.info(f"Loading books from: {books_path}")
    books_raw = load_books(books_path)

    logger.info(f"Loading borrow records from: {records_path}")
    records_raw = load_records(records_path)
    print(f"Laoded data")

    #validate
    books_df = validate_books(books_raw)
    valid_book_ids = set(books_df["book_id"])
    logger.info(f"Valid books loaded: {len(books_df)}")

    records_df = validate_records(records_raw, valid_book_ids)
    logger.info(f"Valid borrow records after validation: {len(records_df)}")

    if records_df.empty:
        logger.warning("No valid borrow records to process. Exiting.")
        return {}
    print(f"Validated data")

    # calculate fines
    enriched_df = calculate_fines(records_df, books_df)
    print("Calculated fines")

    #build reports
    fine_report = build_fine_report(enriched_df)
    book_summary = build_book_usage_summary(enriched_df)

    #outputt
    paths = save_reports(fine_report, book_summary, output_dir)
    logger.info("Pipeline complete")

    total_fine = fine_report["fine_amount"].sum()
    late_count = fine_report["is_late"].sum()
    print(f"  Records processed : {len(fine_report)}")
    print(f"  Late returns      : {late_count}")
    print(f"  Total fines       : Rs{total_fine:.2f}")
    print(f"  Outputs saved to  : {os.path.abspath(output_dir)}/")

    return paths


if __name__ == "__main__":
    run()