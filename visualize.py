import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)

# -------------------------------------------------
# 1. SATISFACTION BY CATEGORY
# -------------------------------------------------

category_file = "results/category_satisfaction.csv"

if os.path.exists(category_file):

    data = pd.read_csv(category_file)

    for model in data["model_name"].unique():

        for budget in data["budget"].unique():

            subset = data[
                (data["model_name"] == model)
                & (data["budget"] == budget)
            ]

            if subset.empty:
                continue

            plt.figure()

            plt.bar(
                subset["category"],
                subset["satisfaction"]
            )

            plt.ylim(0, 1)

            plt.xlabel("Constraint Category")
            plt.ylabel("Satisfaction Rate")

            plt.title(
                f"{model} - {budget} - Category Satisfaction"
            )

            plt.xticks(rotation=45)

            plt.tight_layout()

            filename = (
                f"results/figures/"
                f"{model}_{budget}_category.png"
            )

            plt.savefig(filename)
            plt.close()

# -------------------------------------------------
# 2. MODEL COMPARISON
# -------------------------------------------------

overall_file = "results/overall_satisfaction.csv"

if os.path.exists(overall_file):

    data = pd.read_csv(overall_file)

    plt.figure()

    for budget in data["budget"].unique():

        subset = data[
            data["budget"] == budget
        ]

        plt.bar(
            subset["model_name"] + "_" + budget,
            subset["satisfaction"],
        )

    plt.ylim(0, 1)

    plt.xlabel("Model and Budget")
    plt.ylabel("Satisfaction Rate")

    plt.title("Overall Constraint Satisfaction")

    plt.tight_layout()

    plt.savefig(
        "results/figures/overall_comparison.png"
    )

    plt.close()

# -------------------------------------------------
# 3. SATISFACTION BY CONSTRAINT COUNT
# -------------------------------------------------

count_file = "results/constraint_count_satisfaction.csv"

if os.path.exists(count_file):

    data = pd.read_csv(count_file)

    for model in data["model_name"].unique():

        for budget in data["budget"].unique():

            subset = data[
                (data["model_name"] == model)
                & (data["budget"] == budget)
            ]

            if subset.empty:
                continue

            plt.figure()

            plt.plot(
                subset["constraint_count"],
                subset["mean_prompt_satisfaction"],
                marker="o"
            )

            plt.xlabel("Constraint Count")
            plt.ylabel("Mean Prompt Satisfaction")

            plt.ylim(0, 1)

            plt.title(
                f"{model} - {budget} - Constraint Count"
            )

            plt.tight_layout()

            plt.savefig(
                f"results/figures/"
                f"{model}_{budget}_constraint_count.png"
            )

            plt.close()

# -------------------------------------------------
# 4. LENGTH COMPLIANCE
# -------------------------------------------------

length_file = "results/length_compliance.csv"

if os.path.exists(length_file):

    data = pd.read_csv(length_file)

    plt.figure()

    labels = (
        data["model_name"]
        + "_"
        + data["budget"]
    )

    plt.bar(
        labels,
        data["length_compliance"]
    )

    plt.ylim(0, 1)

    plt.xlabel("Model and Budget")
    plt.ylabel("Length Compliance")

    plt.title("Word Limit Compliance")

    plt.tight_layout()

    plt.savefig(
        "results/figures/length_compliance.png"
    )

    plt.close()

print("Figures saved.")