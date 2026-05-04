import pandas as pd
import logging

logger = logging.getLogger(__name__)

BORROW_DURATION_DAYS = 5 


def calculate_fines(records_df: pd.DataFrame, books_df: pd.DataFrame) -> pd.DataFrame:
    # merge to pull in fine_per_day and book_name
    merged = records_df.merge(
        books_df[["book_id", "book_name", "fine_per_day"]],
        on="book_id",
        how="left",
    )

    merged["due_date"] = merged["borrow_date"] + pd.Timedelta(days=BORROW_DURATION_DAYS)
    merged["days_borrowed"] = (merged["return_date"] - merged["borrow_date"]).dt.days
    merged["extra_days"] = (merged["return_date"] - merged["due_date"]).dt.days.clip(lower=0)
    merged["is_late"] = merged["extra_days"] > 0
    merged["fine_amount"] = merged["extra_days"] * merged["fine_per_day"]

    logger.info(
        f"Processed {len(merged)} records | "
        f"Late returns: {merged['is_late'].sum()} | "
        f"Total fines: Rs.{merged['fine_amount'].sum():.2f}"
    )
    return merged


def build_fine_report(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Produces the fine_report with one row per borrow record."""
    cols = [
        "record_id",
        "user_id",
        "book_id",
        "book_name",
        "borrow_date",
        "return_date",
        "due_date",
        "days_borrowed",
        "extra_days",
        "is_late",
        "fine_per_day",
        "fine_amount",
    ]
   
    report = enriched_df[cols].copy()
    return report


def build_book_usage_summary(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Produces per-book aggregated usage statistics."""
    summary = (
        enriched_df.groupby(["book_id", "book_name"], as_index=False)
        .agg(
            total_borrows=("record_id", "count"),
            late_returns=("is_late", "sum"),
            total_fine_collected=("fine_amount", "sum"),
            avg_days_borrowed=("days_borrowed", "mean"),
        )
    )
    summary["avg_days_borrowed"] = summary["avg_days_borrowed"].round(2)
    summary["total_fine_collected"] = summary["total_fine_collected"].round(2)
    summary = summary.sort_values("total_borrows", ascending=False).reset_index(drop=True)
    return summary