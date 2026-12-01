import os
import re
import pandas as pd

INPUT_FILE = "results/responses.csv"
OUTPUT_FILE = "results/automatic_evaluation.csv"

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

responses = pd.read_csv(INPUT_FILE)

benchmark = pd.read_csv("benchmark.csv")

# Remove failed responses
responses = responses[
    responses["status"] == "success"
].copy()

responses = responses.merge(
    benchmark[
        ["prompt_id", "word_limit"]
    ],
    on="prompt_id",
    how="left"
)


def word_count(text):

    text = str(text)

    return len(
        re.findall(
            r"\b[\w'-]+\b",
            text
        )
    )


def sentence_count(text):

    text = str(text).strip()

    if not text:
        return 0

    return len(
        re.findall(
            r'[.!?](?:\s|$)',
            text
        )
    )


def bullet_count(text):

    return len(
        re.findall(
            r"(?m)^\s*[-*]\s+",
            str(text)
        )
    )


def numbered_count(text):

    return len(
        re.findall(
            r"(?m)^\s*\d+[.)]\s+",
            str(text)
        )
    )


def paragraph_count(text):

    parts = [
        p.strip()
        for p in str(text).split("\n\n")
        if p.strip()
    ]

    return len(parts)


responses["word_count"] = responses[
    "response"
].apply(word_count)

responses["sentence_count"] = responses[
    "response"
].apply(sentence_count)

responses["bullet_count"] = responses[
    "response"
].apply(bullet_count)

responses["numbered_count"] = responses[
    "response"
].apply(numbered_count)

responses["paragraph_count"] = responses[
    "response"
].apply(paragraph_count)

# Word limit compliance
def check_word_limit(row):

    limit = row["word_limit"]

    if pd.isna(limit):
        return None

    return int(
        row["word_count"] <= int(limit)
    )


responses["word_limit_satisfied"] = responses.apply(
    check_word_limit,
    axis=1
)

responses.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Saved:", OUTPUT_FILE)

print("\nBasic statistics:")

print(
    responses.groupby(
        ["model_name", "budget"]
    )[
        [
            "word_count",
            "sentence_count",
            "bullet_count",
            "numbered_count",
            "paragraph_count",
        ]
    ].mean()
)
def exact_sentence_count(text, expected):
    
    return sentence_count(text) == expected


def exact_bullet_count(text, expected):

    return bullet_count(text) == expected


def exact_numbered_count(text, expected):

    return numbered_count(text) == expected


def exact_paragraph_count(text, expected):

    return paragraph_count(text) == expected


def contains_terms(text, terms):

    text = str(text).lower()

    return all(
        term.lower() in text
        for term in terms
    )


def under_word_limit(text, limit):

    return word_count(text) <= limit
text = """
- Solar energy uses sunlight.
- Wind energy uses wind.
- Hydropower uses moving water.
"""

print(exact_bullet_count(text, 3))

print(
    contains_terms(
        text,
        ["solar", "wind", "hydropower"]
    )
)