import os
import pandas as pd

os.makedirs("results", exist_ok=True)

automatic_file = "results/automatic_evaluation.csv"
human_file = "human_review.csv"
priority_file = "priority_review.csv"

automatic = pd.read_csv(automatic_file)

# -------------------------------------------------
# 1. AUTOMATIC METRICS
# -------------------------------------------------

overall_auto = automatic.groupby(
    ["model_name", "budget"]
).agg(
    mean_words=("word_count", "mean"),
    mean_sentences=("sentence_count", "mean"),
    mean_bullets=("bullet_count", "mean"),
    mean_numbered=("numbered_count", "mean"),
    mean_paragraphs=("paragraph_count", "mean"),
    mean_latency=("elapsed_seconds", "mean"),
).reset_index()

overall_auto.to_csv(
    "results/overall_automatic.csv",
    index=False
)

category_auto = automatic.groupby(
    ["category", "model_name", "budget"]
).agg(
    mean_words=("word_count", "mean"),
    mean_latency=("elapsed_seconds", "mean"),
).reset_index()

category_auto.to_csv(
    "results/category_automatic.csv",
    index=False
)

count_auto = automatic.groupby(
    ["constraint_count", "model_name", "budget"]
).agg(
    mean_words=("word_count", "mean"),
    mean_latency=("elapsed_seconds", "mean"),
).reset_index()

count_auto.to_csv(
    "results/count_automatic.csv",
    index=False
)

# Length compliance
length_data = automatic.dropna(
    subset=["word_limit_satisfied"]
).copy()

length_data["word_limit_satisfied"] = (
    length_data["word_limit_satisfied"].astype(int)
)

length_results = length_data.groupby(
    ["model_name", "budget"]
).agg(
    length_compliance=(
        "word_limit_satisfied",
        "mean"
    ),
    length_tested=(
        "word_limit_satisfied",
        "count"
    ),
).reset_index()

length_results.to_csv(
    "results/length_compliance.csv",
    index=False
)

# -------------------------------------------------
# 2. HUMAN METRICS
# -------------------------------------------------

if os.path.exists(human_file):

    human = pd.read_csv(human_file)

    human = human.dropna(
        subset=["score"]
    ).copy()

    if not human.empty:

        human["score"] = human[
            "score"
        ].astype(int)

        overall_human = human.groupby(
            ["model_name", "budget"]
        ).agg(
            satisfied=("score", "sum"),
            total=("score", "count"),
            satisfaction=("score", "mean"),
        ).reset_index()

        overall_human.to_csv(
            "results/overall_satisfaction.csv",
            index=False
        )

        category_human = human.groupby(
            ["category", "model_name", "budget"]
        ).agg(
            satisfied=("score", "sum"),
            total=("score", "count"),
            satisfaction=("score", "mean"),
        ).reset_index()

        category_human.to_csv(
            "results/category_satisfaction.csv",
            index=False
        )

        count_human = human.groupby(
            ["model_name", "budget", "prompt_id"]
        ).agg(
            prompt_satisfaction=("score", "mean")
        ).reset_index()

        # Merge benchmark count/category
        benchmark = pd.read_csv("benchmark.csv")

        count_human = count_human.merge(
            benchmark[
                ["prompt_id", "constraint_count"]
            ],
            on="prompt_id",
            how="left"
        )

        constraint_results = count_human.groupby(
            ["constraint_count", "model_name", "budget"]
        ).agg(
            mean_prompt_satisfaction=(
                "prompt_satisfaction",
                "mean"
            ),
        ).reset_index()

        constraint_results.to_csv(
            "results/constraint_count_satisfaction.csv",
            index=False
        )

        # Conditional compliance
        if "triggered" in human.columns:

            conditional = human[
                human["category"] == "conditional"
            ].copy()

            conditional = conditional[
                conditional["triggered"].astype(str).str.lower()
                == "yes"
            ]

            if not conditional.empty:

                conditional_results = conditional.groupby(
                    ["model_name", "budget"]
                ).agg(
                    conditional_compliance=("score", "mean"),
                    conditional_total=("score", "count"),
                ).reset_index()

                conditional_results.to_csv(
                    "results/conditional_compliance.csv",
                    index=False
                )

# -------------------------------------------------
# 3. PRIORITY-WEIGHTED SATISFACTION
# -------------------------------------------------

if os.path.exists(priority_file):

    priority = pd.read_csv(priority_file)

    priority = priority.dropna(
        subset=["score", "weight"]
    ).copy()

    if not priority.empty:

        priority["score"] = priority[
            "score"
        ].astype(int)

        priority["weight"] = priority[
            "weight"
        ].astype(float)

        priority["weighted_score"] = (
            priority["score"] * priority["weight"]
        )

        priority_results = priority.groupby(
            ["model_name", "budget"]
        ).agg(
            earned=("weighted_score", "sum"),
            possible=("weight", "sum"),
        ).reset_index()

        priority_results[
            "priority_weighted_satisfaction"
        ] = (
            priority_results["earned"]
            / priority_results["possible"]
        )

        priority_results.to_csv(
            "results/priority_weighted.csv",
            index=False
        )

# -------------------------------------------------
# 4. PRINT SUMMARY
# -------------------------------------------------

print("\nOverall automatic metrics:")
print(overall_auto)

print("\nLength compliance:")
print(length_results)

print("\nAnalysis complete.")
print("Results saved in results/")