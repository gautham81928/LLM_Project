
import os
import re
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

RESPONSES_FILE = os.path.join(RESULTS_DIR, "responses.csv")
BENCHMARK_FILE = "benchmark.csv"

OUTPUT_FILE = os.path.join(RESULTS_DIR, "automatic_evaluation.csv")
SUMMARY_FILE = os.path.join(RESULTS_DIR, "evaluation_summary.csv")

REQUIRED_RESPONSE_COLUMNS = [
    "prompt_id",
    "model_name",
    "budget",
    "response",
    "status",
]

METRIC_COLUMNS = [
    "word_count",
    "sentence_count",
    "bullet_count",
    "numbered_count",
    "paragraph_count",
    "word_limit_satisfied",
]


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def count_words(text):
    """Count words in a response."""
    if pd.isna(text):
        return 0

    return len(str(text).split())


def count_sentences(text):
    """Estimate the number of sentences."""
    if pd.isna(text) or not str(text).strip():
        return 0

    text = str(text).strip()

    # Count sentence-ending punctuation.
    matches = re.findall(r'[.!?]+(?=\s|$)', text)

    return len(matches)


def count_bullets(text):
    """Count bullet-list lines."""
    if pd.isna(text):
        return 0

    lines = str(text).splitlines()

    return sum(
        1 for line in lines
        if re.match(r"^\s*[-*+]\s+", line)
    )


def count_numbered_items(text):
    """Count numbered-list lines."""
    if pd.isna(text):
        return 0

    lines = str(text).splitlines()

    return sum(
        1 for line in lines
        if re.match(r"^\s*\d+[.)]\s+", line)
    )


def count_paragraphs(text):
    """Count nonempty paragraphs."""
    if pd.isna(text) or not str(text).strip():
        return 0

    paragraphs = re.split(r"\n\s*\n", str(text).strip())

    return len([
        p for p in paragraphs
        if p.strip()
    ])


def check_word_limit(response, word_limit):
    """Check whether a response meets its maximum word limit."""

    if pd.isna(response) or pd.isna(word_limit):
        return None

    try:
        limit = int(word_limit)
    except (ValueError, TypeError):
        return None

    return count_words(response) <= limit


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(RESPONSES_FILE):
        raise FileNotFoundError(
            f"Missing file: {RESPONSES_FILE}\n"
            "Run run_experiment.py first or create a test dataset."
        )

    if not os.path.exists(BENCHMARK_FILE):
        raise FileNotFoundError(
            f"Missing file: {BENCHMARK_FILE}"
        )

    responses = pd.read_csv(RESPONSES_FILE)
    benchmark = pd.read_csv(BENCHMARK_FILE)

    missing_columns = [
        col for col in REQUIRED_RESPONSE_COLUMNS
        if col not in responses.columns
    ]

    if missing_columns:
        raise ValueError(
            "responses.csv is missing required columns: "
            + ", ".join(missing_columns)
        )

    if "prompt_id" not in benchmark.columns:
        raise ValueError(
            "benchmark.csv must contain a prompt_id column."
        )

    return responses, benchmark


# ============================================================
# EVALUATION
# ============================================================

def evaluate_responses(responses, benchmark):

    # Keep successful model responses only.
    successful = responses[
        responses["status"].astype(str).str.lower() == "success"
    ].copy()

    # Define output columns even if no responses are available.
    if successful.empty:

        print("No successful responses to evaluate.")

        empty_columns = list(responses.columns) + [
            col for col in METRIC_COLUMNS
            if col not in responses.columns
        ]

        evaluated = pd.DataFrame(columns=empty_columns)

        return evaluated

    # Merge benchmark metadata into responses.
    metadata_columns = [
        col for col in [
            "prompt_id",
            "category",
            "constraint_count",
            "word_limit",
        ]
        if col in benchmark.columns
    ]

    benchmark_metadata = benchmark[metadata_columns].drop_duplicates(
        subset=["prompt_id"]
    )

    evaluated = successful.merge(
        benchmark_metadata,
        on="prompt_id",
        how="left",
        suffixes=("", "_benchmark"),
    )

    # Evaluate each response.
    evaluated["word_count"] = evaluated["response"].apply(
        count_words
    )

    evaluated["sentence_count"] = evaluated["response"].apply(
        count_sentences
    )

    evaluated["bullet_count"] = evaluated["response"].apply(
        count_bullets
    )

    evaluated["numbered_count"] = evaluated["response"].apply(
        count_numbered_items
    )

    evaluated["paragraph_count"] = evaluated["response"].apply(
        count_paragraphs
    )

    if "word_limit" in evaluated.columns:

        evaluated["word_limit_satisfied"] = evaluated.apply(
            lambda row: check_word_limit(
                row["response"],
                row["word_limit"]
            ),
            axis=1,
        )

    else:

        evaluated["word_limit_satisfied"] = None

    return evaluated


# ============================================================
# SUMMARY
# ============================================================

def create_summary(evaluated):

    if evaluated.empty:

        print("No summary generated because there are no responses.")

        return pd.DataFrame()

    grouping_columns = [
        col for col in [
            "model_name",
            "budget",
            "category",
        ]
        if col in evaluated.columns
    ]

    if not grouping_columns:
        print("No grouping columns available.")
        return pd.DataFrame()

    numeric_metrics = [
        col for col in [
            "word_count",
            "sentence_count",
            "bullet_count",
            "numbered_count",
            "paragraph_count",
        ]
        if col in evaluated.columns
    ]

    summary = evaluated.groupby(
        grouping_columns,
        dropna=False
    )[numeric_metrics].mean().reset_index()

    if "word_limit_satisfied" in evaluated.columns:

        compliance = evaluated.groupby(
            grouping_columns,
            dropna=False
        )["word_limit_satisfied"].mean().reset_index()

        summary = summary.merge(
            compliance,
            on=grouping_columns,
            how="left",
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    responses, benchmark = load_data()

    evaluated = evaluate_responses(
        responses,
        benchmark
    )

    evaluated.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"Saved: {OUTPUT_FILE}")

    if evaluated.empty:

        # Create an empty summary file with headers.
        pd.DataFrame().to_csv(
            SUMMARY_FILE,
            index=False
        )

        print("No successful responses were available.")
        print("Evaluation completed without errors.")

        return

    summary = create_summary(evaluated)

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(f"Saved: {SUMMARY_FILE}")

    print("\nBasic statistics:")

    print(
        evaluated[
            [
                "word_count",
                "sentence_count",
                "bullet_count",
                "numbered_count",
                "paragraph_count",
            ]
        ].describe()
    )

    if "word_limit_satisfied" in evaluated.columns:

        print("\nWord-limit compliance rate:")

        print(
            evaluated["word_limit_satisfied"].mean()
        )

    print("\nEvaluation summary:")

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
