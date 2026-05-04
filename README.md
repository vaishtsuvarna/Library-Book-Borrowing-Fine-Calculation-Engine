# Library Book Borrowing & Fine Calculation Engine

A Python application that processes library borrow records, validates data, calculates late return fines, and generates visual reports.

---

## Project Structure

```
userstory15/
├── main.py                 
├── src/
│   ├── loader.py            
│   ├── validator.py    
│   ├── fine_calculator.py      
│   ├── reporter.py         
│   └── visualization.py  
├── tests/
│   └── test_lib.py         
├── data/
│   ├── books.csv
│   └── borrow_records.csv
├── output/                 
│   ├── fine_report.csv
│   ├── book_usage_summary.csv
│   └── charts/
│       ├── heatmap_user_book.png
│       └── boxplot_days_borrowed.png
├── pytest.ini
├── .gitignore
└── README.md
```

---

## Setup

**1. Clone the repo**
```bash
git clone <repo-url>
cd userstory15
```

**2. Create and activate virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install pandas matplotlib seaborn pytest pytest-cov
```

---

## Usage

**Run the main pipeline**
```bash
python main.py
```
Outputs saved to `output/fine_report.csv` and `output/book_usage_summary.csv`

**Generate visualizations**
```bash
python src/visualizations.py
```
Charts saved to `output/charts/`

---

## Business Rules

| Rule | Detail |
|---|---|
| Borrow duration allowed | 5 days |
| Fine per extra day | Rs. 20 |
| Late fine formula | `extra_days x fine_per_day` |

---

## Input File Format

**books.csv**
```
book_id, book_name, available_copies, fine_per_day
```

**borrow_records.csv**
```
record_id, user_id, book_id, borrow_date, return_date
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=term-missing
```

> Coverage: 99% across all modules
