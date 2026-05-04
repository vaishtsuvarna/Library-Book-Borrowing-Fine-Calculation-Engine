import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", palette="muted")
CHART_DIR = os.path.join("output", "charts")


def _load_data(output_dir: str = "output"):
    fine_path    = os.path.join(output_dir, "fine_report.csv")
    summary_path = os.path.join(output_dir, "book_usage_summary.csv")

    if not os.path.exists(fine_path):
        raise FileNotFoundError(f"fine_report.csv not found in '{output_dir}'. Run main.py first.")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"book_usage_summary.csv not found in '{output_dir}'. Run main.py first.")

    fine_df    = pd.read_csv(fine_path,    parse_dates=["borrow_date", "return_date", "due_date"])
    summary_df = pd.read_csv(summary_path)
    return fine_df, summary_df

def plot_heatmap(fine_df: pd.DataFrame, chart_dir: str = CHART_DIR) -> str:
    pivot = (
        fine_df.groupby(["user_id", "book_name"])
        .size()
        .reset_index(name="borrow_count")
        .pivot(index="user_id", columns="book_name", values="borrow_count")
        .fillna(0)
        .astype(int)
    )

    n_users = pivot.shape[0]
    n_books = pivot.shape[1]
    fig_w   = max(8, n_books * 1.4)
    fig_h   = max(5, n_users * 0.7)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        pivot,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Times Borrowed"},
        ax=ax,
    )
    ax.set_title("Borrow Frequency: User x Book", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Book", fontsize=11)
    ax.set_ylabel("User", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()

    os.makedirs(chart_dir, exist_ok=True)
    path = os.path.join(chart_dir, "heatmap_user_book.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap  -> {path}")
    return path


def plot_boxplot(fine_df: pd.DataFrame, chart_dir: str = CHART_DIR) -> str:
    # label each point with its status for the legend
    fine_df = fine_df.copy()
    fine_df["status"] = fine_df["is_late"].map({True: "Late", False: "On Time"})

    n_books = fine_df["book_name"].nunique()
    fig_w   = max(8, n_books * 1.6)

    fig, ax = plt.subplots(figsize=(fig_w, 6))

    # base boxplot 
    sns.boxplot(
        data=fine_df,
        x="book_name",
        y="days_borrowed",
        color="lightgrey",
        width=0.45,
        fliersize=0,         
        linewidth=1.2,
        ax=ax,
    )

    # overlay individual data points coloured by late / on-time
    palette = {"Late": "#e74c3c", "On Time": "#2980b9"}
    sns.stripplot(
        data=fine_df,
        x="book_name",
        y="days_borrowed",
        hue="status",
        palette=palette,
        size=8,
        jitter=True,
        dodge=False,
        linewidth=0.5,
        ax=ax,
    )

    # draw due-date line
    ax.axhline(y=5, color="orange", linestyle="--", linewidth=1.4, label="Due limit (5 days)")

    ax.set_title("Days Borrowed per Book (Boxplot + Data Points)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Book", fontsize=11)
    ax.set_ylabel("Days Borrowed", fontsize=11)
    ax.tick_params(axis="x", rotation=20)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, title="Status", fontsize=9, title_fontsize=9)

    fig.tight_layout()

    os.makedirs(chart_dir, exist_ok=True)
    path = os.path.join(chart_dir, "boxplot_days_borrowed.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved boxplot  -> {path}")
    return path

def run_visualizations(output_dir: str = "output", chart_dir: str = CHART_DIR):
    fine_df, _ = _load_data(output_dir)
    heatmap_path = plot_heatmap(fine_df, chart_dir)
    boxplot_path = plot_boxplot(fine_df, chart_dir)
    return {"heatmap": heatmap_path, "boxplot": boxplot_path}


if __name__ == "__main__":
    run_visualizations()