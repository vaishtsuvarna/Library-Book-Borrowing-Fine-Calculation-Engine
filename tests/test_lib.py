import os
import sys
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from validator import validate_books, validate_records
from fine_calculator import calculate_fines, build_fine_report, build_book_usage_summary, BORROW_DURATION_DAYS
from reporter import save_csv, save_reports
from loader import load_books, load_records
from visualization import plot_heatmap, plot_boxplot, _load_data, run_visualizations

@pytest.fixture
def valid_books_df():
    return pd.DataFrame({
        "book_id":          ["B001", "B002", "B003"],
        "book_name":        ["The Alchemist", "Atomic Habits", "Clean Code"],
        "available_copies": [3, 2, 1],
        "fine_per_day":     [20, 20, 20],
    })


@pytest.fixture
def valid_records_df():
    return pd.DataFrame({
        "record_id":   ["R001", "R002", "R003"],
        "user_id":     ["U01",  "U02",  "U01"],
        "book_id":     ["B001", "B002", "B001"],
        "borrow_date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-10"]),
        "return_date": pd.to_datetime(["2024-01-04", "2024-01-10", "2024-01-18"]),
    })

@pytest.fixture
def enriched_df(valid_books_df, valid_records_df):
    return calculate_fines(valid_records_df, valid_books_df)

#validation test for books
class TestValidateBooks:

    def test_valid_books_returned_clean(self, valid_books_df):
        result = validate_books(valid_books_df)
        assert len(result) == 3
        assert list(result["book_id"]) == ["B001", "B002", "B003"]

    def test_missing_column_raises(self):
        bad_df = pd.DataFrame({"book_id": ["B001"], "book_name": ["X"]})
        with pytest.raises(ValueError, match="missing columns"):
            validate_books(bad_df)

    def test_book_id_stripped_of_whitespace(self):
        df = pd.DataFrame({
            "book_id": ["  B001  "], "book_name": ["X"],
            "available_copies": [1], "fine_per_day": [20]
        })
        result = validate_books(df)
        assert result["book_id"].iloc[0] == "B001"

    def test_invalid_book_rejected_missing_name(self):
        #missing book_name should cause the row to be dropped
        df = pd.DataFrame({
            "book_id":          ["B001", "B002"],
            "book_name":        ["Good Book", None],
            "available_copies": [1, 1],
            "fine_per_day":     [20, 20],
        })
        result = validate_books(df)
        assert len(result) == 1
        assert result["book_id"].iloc[0] == "B001"

    def test_empty_book_id_dropped(self):
        df = pd.DataFrame({
            "book_id": ["", "B001"], "book_name": ["X", "Y"],
            "available_copies": [1, 1], "fine_per_day": [20, 20]
        })
        result = validate_books(df)
        assert len(result) == 1

    def test_nan_book_id_string_dropped(self):
        # "nan" as a literal string (e.g. corrupted CSV) must be dropped
        df = pd.DataFrame({
            "book_id": ["nan", "B001"], "book_name": ["X", "Y"],
            "available_copies": [1, 1], "fine_per_day": [20, 20]
        })
        result = validate_books(df)
        assert len(result) == 1

    def test_fine_per_day_coerced_to_numeric(self):
        df = pd.DataFrame({
            "book_id": ["B001"], "book_name": ["X"],
            "available_copies": [1], "fine_per_day": ["bad"]
        })
        result = validate_books(df)
        assert result["fine_per_day"].iloc[0] == 20.0   # fallback default

    def test_available_copies_coerced(self):
        df = pd.DataFrame({
            "book_id": ["B001"], "book_name": ["X"],
            "available_copies": ["bad"], "fine_per_day": [20]
        })
        result = validate_books(df)
        assert result["available_copies"].iloc[0] == 0

#validation tests for records
class TestValidateRecords:

    def test_valid_records_pass_through(self, valid_records_df):
        ids = {"B001", "B002"}
        result = validate_records(valid_records_df, ids)
        assert len(result) == 3

    def test_invalid_book_rejected(self):
        #invalid book_id should cause the record to be dropped
        df = pd.DataFrame({
            "record_id":   ["R001", "R002"],
            "user_id":     ["U01",  "U02"],
            "book_id":     ["B001", "B999"],          # B999 unknown
            "borrow_date": ["2024-01-01", "2024-01-01"],
            "return_date": ["2024-01-04", "2024-01-04"],
        })
        result = validate_records(df, valid_book_ids={"B001"})
        assert len(result) == 1
        assert result["book_id"].iloc[0] == "B001"

    def test_invalid_date_ignored(self):
        #invalid dates should cause the record to be dropped
        df = pd.DataFrame({
            "record_id":   ["R001", "R002"],
            "user_id":     ["U01",  "U02"],
            "book_id":     ["B001", "B001"],
            "borrow_date": ["2024-01-01", "not-a-date"],
            "return_date": ["2024-01-05", "2024-01-05"],
        })
        result = validate_records(df, valid_book_ids={"B001"})
        assert len(result) == 1

    def test_return_before_borrow_ignored(self):
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": ["2024-01-10"],
            "return_date": ["2024-01-05"],   # before borrow
        })
        result = validate_records(df, valid_book_ids={"B001"})
        assert len(result) == 0

    def test_missing_column_raises(self):
        bad_df = pd.DataFrame({"record_id": ["R1"], "user_id": ["U1"]})
        with pytest.raises(ValueError, match="missing columns"):
            validate_records(bad_df, valid_book_ids={"B001"})

    def test_book_id_whitespace_stripped(self):
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["  B001  "],
            "borrow_date": ["2024-01-01"],
            "return_date": ["2024-01-04"],
        })
        result = validate_records(df, valid_book_ids={"B001"})
        assert len(result) == 1

#calculate_fines tests
class TestCalculateFines:

    def test_no_fine_within_due_date(self, valid_books_df):
        #returning within 5 days should yield no fine
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
            "return_date": pd.to_datetime(["2024-01-04"]),  # 3 days, within 5
        })
        result = calculate_fines(df, valid_books_df)
        assert result["fine_amount"].iloc[0] == 0
        assert result["is_late"].iloc[0] == False

    def test_fine_calculation(self, valid_books_df):
        #returning after 5 days should calculate fine correctly
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
            "return_date": pd.to_datetime(["2024-01-08"]),  # 7 days, 2 extra
        })
        result = calculate_fines(df, valid_books_df)
        assert result["extra_days"].iloc[0] == 2
        assert result["fine_amount"].iloc[0] == 40   # 2 * Rs.20

    def test_late_return_flag(self, valid_books_df):
        #is_late must be True when returned after due date
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
            "return_date": pd.to_datetime(["2024-01-10"]),  # 9 days, 4 extra
        })
        result = calculate_fines(df, valid_books_df)
        assert result["is_late"].iloc[0] == True

    def test_exactly_on_due_date_no_fine(self, valid_books_df):
        #Return exactly on day 5 should haveno fine.
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
            "return_date": pd.to_datetime(["2024-01-06"]),  # exactly 5 days
        })
        result = calculate_fines(df, valid_books_df)
        assert result["fine_amount"].iloc[0] == 0
        assert result["is_late"].iloc[0] == False

    def test_due_date_computed_correctly(self, valid_books_df):
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-03-01"]),
            "return_date": pd.to_datetime(["2024-03-04"]),
        })
        result = calculate_fines(df, valid_books_df)
        expected_due = pd.Timestamp("2024-03-06")
        assert result["due_date"].iloc[0] == expected_due

    def test_days_borrowed_correct(self, valid_books_df):
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "user_id":     ["U01"],
            "book_id":     ["B001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
            "return_date": pd.to_datetime(["2024-01-08"]),
        })
        result = calculate_fines(df, valid_books_df)
        assert result["days_borrowed"].iloc[0] == 7


class TestBuildFineReport:

    def test_report_has_required_columns(self, enriched_df):
        report = build_fine_report(enriched_df)
        required = {"record_id", "user_id", "book_id", "book_name",
                    "borrow_date", "return_date", "due_date",
                    "days_borrowed", "extra_days", "is_late",
                    "fine_per_day", "fine_amount"}
        assert required.issubset(set(report.columns))

    def test_report_row_count_matches(self, enriched_df):
        report = build_fine_report(enriched_df)
        assert len(report) == len(enriched_df)

    def test_numeric_columns_stay_numeric(self, enriched_df):
        report = build_fine_report(enriched_df)
        for col in ["days_borrowed", "extra_days", "fine_per_day", "fine_amount"]:
            assert pd.api.types.is_numeric_dtype(report[col]), f"{col} should be numeric"

    def test_dates_stay_datetime(self, enriched_df):
        report = build_fine_report(enriched_df)
        for col in ["borrow_date", "return_date", "due_date"]:
            assert pd.api.types.is_datetime64_any_dtype(report[col]), f"{col} should be datetime"


class TestBuildBookUsageSummary:

    def test_summary_has_required_columns(self, enriched_df):
        summary = build_book_usage_summary(enriched_df)
        for col in ["book_id", "book_name", "total_borrows", "late_returns",
                    "total_fine_collected", "avg_days_borrowed"]:
            assert col in summary.columns

    def test_summary_aggregates_correctly(self, valid_books_df, valid_records_df):
        # R001 and R003 both borrow B001 — total_borrows for B001 should be 2
        enriched = calculate_fines(valid_records_df, valid_books_df)
        summary  = build_book_usage_summary(enriched)
        b001_row = summary[summary["book_id"] == "B001"]
        assert b001_row["total_borrows"].iloc[0] == 2

    def test_summary_sorted_by_total_borrows(self, enriched_df):
        summary = build_book_usage_summary(enriched_df)
        assert summary["total_borrows"].is_monotonic_decreasing or \
               summary["total_borrows"].iloc[0] >= summary["total_borrows"].iloc[-1]

#reporter tests
class TestReporter:

    def test_save_csv_creates_file(self, tmp_path, valid_books_df):
        path = save_csv(valid_books_df, str(tmp_path), "test.csv")
        assert os.path.exists(path)

    def test_save_csv_content_correct(self, tmp_path, valid_books_df):
        path  = save_csv(valid_books_df, str(tmp_path), "test.csv")
        reloaded = pd.read_csv(path)
        assert len(reloaded) == len(valid_books_df)
        assert list(reloaded.columns) == list(valid_books_df.columns)

    def test_save_csv_datetime_formatted(self, tmp_path):
        df = pd.DataFrame({
            "record_id":   ["R001"],
            "borrow_date": pd.to_datetime(["2024-01-01"]),
        })
        path     = save_csv(df, str(tmp_path), "test.csv")
        reloaded = pd.read_csv(path)
        assert reloaded["borrow_date"].iloc[0] == "2024-01-01"

    def test_save_reports_returns_both_paths(self, tmp_path, enriched_df):
        fine_report  = build_fine_report(enriched_df)
        book_summary = build_book_usage_summary(enriched_df)
        paths = save_reports(fine_report, book_summary, str(tmp_path))
        assert "fine_report"       in paths
        assert "book_usage_summary" in paths
        assert os.path.exists(paths["fine_report"])
        assert os.path.exists(paths["book_usage_summary"])

    def test_save_csv_creates_output_dir(self, tmp_path):
        new_dir = os.path.join(str(tmp_path), "nested", "dir")
        df = pd.DataFrame({"a": [1]})
        save_csv(df, new_dir, "test.csv")
        assert os.path.exists(new_dir)

#loader tests
class TestLoader:

    def test_load_books_success(self, tmp_path):
        csv = tmp_path / "books.csv"
        csv.write_text("book_id,book_name,available_copies,fine_per_day\nB001,X,1,20\n")
        df = load_books(str(csv))
        assert len(df) == 1

    def test_load_books_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_books(str(tmp_path / "missing.csv"))

    def test_load_books_empty_raises(self, tmp_path):
        csv = tmp_path / "books.csv"
        csv.write_text("book_id,book_name,available_copies,fine_per_day\n")
        with pytest.raises(ValueError, match="empty"):
            load_books(str(csv))

    def test_load_records_success(self, tmp_path):
        csv = tmp_path / "records.csv"
        csv.write_text("record_id,user_id,book_id,borrow_date,return_date\nR1,U1,B1,2024-01-01,2024-01-04\n")
        df = load_records(str(csv))
        assert len(df) == 1

    def test_load_records_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_records(str(tmp_path / "missing.csv"))

    def test_load_records_empty_raises(self, tmp_path):
        csv = tmp_path / "records.csv"
        csv.write_text("record_id,user_id,book_id,borrow_date,return_date\n")
        with pytest.raises(ValueError, match="empty"):
            load_records(str(csv))

#visualization tests
@pytest.fixture
def fine_report_df():
    """Minimal fine_report DataFrame for visualization tests."""
    return pd.DataFrame({
        "record_id":    ["R001", "R002", "R003", "R004"],
        "user_id":      ["U01",  "U02",  "U01",  "U02"],
        "book_id":      ["B001", "B002", "B002", "B001"],
        "book_name":    ["The Alchemist", "Atomic Habits", "Atomic Habits", "The Alchemist"],
        "borrow_date":  pd.to_datetime(["2024-01-01"]*4),
        "return_date":  pd.to_datetime(["2024-01-04", "2024-01-10", "2024-01-05", "2024-01-08"]),
        "due_date":     pd.to_datetime(["2024-01-06"]*4),
        "days_borrowed":[3, 9, 4, 7],
        "extra_days":   [0, 4, 0, 2],
        "is_late":      [False, True, False, True],
        "fine_per_day": [20, 20, 20, 20],
        "fine_amount":  [0, 80, 0, 40],
        "status":       ["On Time", "Late", "On Time", "Late"],
    })


class TestVisualizations:

    def test_plot_heatmap_creates_file(self, tmp_path, fine_report_df):
        path = plot_heatmap(fine_report_df, chart_dir=str(tmp_path))
        assert os.path.exists(path)
        assert path.endswith(".png")

    def test_plot_boxplot_creates_file(self, tmp_path, fine_report_df):
        path = plot_boxplot(fine_report_df, chart_dir=str(tmp_path))
        assert os.path.exists(path)
        assert path.endswith(".png")

    def test_load_data_raises_if_fine_report_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="fine_report.csv"):
            _load_data(output_dir=str(tmp_path))

    def test_load_data_raises_if_summary_missing(self, tmp_path):
        # create fine_report but not summary
        fr = tmp_path / "fine_report.csv"
        fr.write_text("record_id,user_id\nR1,U1\n")
        with pytest.raises(FileNotFoundError, match="book_usage_summary.csv"):
            _load_data(output_dir=str(tmp_path))

    def test_load_data_returns_dataframes(self, tmp_path):
        (tmp_path / "fine_report.csv").write_text(
            "record_id,user_id,book_id,borrow_date,return_date,due_date\n"
            "R1,U1,B1,2024-01-01,2024-01-04,2024-01-06\n"
        )
        (tmp_path / "book_usage_summary.csv").write_text(
            "book_id,book_name,total_borrows\nB1,X,1\n"
        )
        fine_df, summary_df = _load_data(output_dir=str(tmp_path))
        assert isinstance(fine_df,    pd.DataFrame)
        assert isinstance(summary_df, pd.DataFrame)

    def test_run_visualizations_returns_paths(self, tmp_path, fine_report_df, monkeypatch):
        """run_visualizations should return dict with heatmap + boxplot keys."""
        # write minimal CSVs so _load_data succeeds
        fine_report_df.to_csv(tmp_path / "fine_report.csv",    index=False)
        pd.DataFrame({"book_id": ["B001"], "book_name": ["X"], "total_borrows": [1]}).to_csv(
            tmp_path / "book_usage_summary.csv", index=False
        )
        chart_dir = str(tmp_path / "charts")
        result = run_visualizations(output_dir=str(tmp_path), chart_dir=chart_dir)
        assert "heatmap" in result
        assert "boxplot" in result
        assert os.path.exists(result["heatmap"])
        assert os.path.exists(result["boxplot"])