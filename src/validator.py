import pandas as pd
import logging

logger = logging.getLogger(__name__)


def validate_books(books_df: pd.DataFrame) -> pd.DataFrame:
    """Validates books DataFrame and returns cleaned version."""
    required_cols = {"book_id", "book_name", "available_copies", "fine_per_day"}
    missing = required_cols - set(books_df.columns)
    if missing:
        raise ValueError(f"books.csv is missing columns: {missing}")

    # book_id stays as string (e.g. "B001") — strip whitespace only
    books_df["book_id"] = books_df["book_id"].astype(str).str.strip()
    # all other numeric columns stay numeric
    books_df["fine_per_day"] = pd.to_numeric(books_df["fine_per_day"], errors="coerce").fillna(20.0)
    books_df["available_copies"] = pd.to_numeric(books_df["available_copies"], errors="coerce").fillna(0).astype(int)

    before = len(books_df)
    books_df = books_df.dropna(subset=["book_name"])
    books_df = books_df[books_df["book_id"] != ""]
    books_df = books_df[books_df["book_id"] != "nan"]
    after = len(books_df)

    if before != after:
        logger.warning(f"Dropped {before - after} invalid book rows.")

    return books_df.reset_index(drop=True)


def validate_records(records_df: pd.DataFrame, valid_book_ids: set) -> pd.DataFrame:
    """Validates borrow records — rejects unknown books and bad dates."""
    required_cols = {"record_id", "user_id", "book_id", "borrow_date", "return_date"}
    missing = required_cols - set(records_df.columns)
    if missing:
        raise ValueError(f"borrow_records.csv is missing columns: {missing}")

    records_df = records_df.copy()

    # book_id stays as string to match books.csv (e.g. "B001")
    records_df["book_id"] = records_df["book_id"].astype(str).str.strip()

    # --- reject unknown books ---
    unknown_mask = ~records_df["book_id"].isin(valid_book_ids)
    if unknown_mask.any():
        logger.warning(
            f"Rejected {unknown_mask.sum()} record(s) with unknown book_id: "
            f"{records_df.loc[unknown_mask, 'book_id'].unique().tolist()}"
        )
    records_df = records_df[~unknown_mask]

    # --- parse & validate dates ---
    records_df["borrow_date"] = pd.to_datetime(records_df["borrow_date"], errors="coerce")
    records_df["return_date"] = pd.to_datetime(records_df["return_date"], errors="coerce")

    bad_dates_mask = records_df["borrow_date"].isna() | records_df["return_date"].isna()
    if bad_dates_mask.any():
        logger.warning(f"Ignored {bad_dates_mask.sum()} record(s) with invalid dates.")
    records_df = records_df[~bad_dates_mask]

    # --- return date must not be before borrow date ---
    illogical_mask = records_df["return_date"] < records_df["borrow_date"]
    if illogical_mask.any():
        logger.warning(f"Ignored {illogical_mask.sum()} record(s) where return_date < borrow_date.")
    records_df = records_df[~illogical_mask]

    return records_df.reset_index(drop=True)