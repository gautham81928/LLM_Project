
import os
import time
import random
import pandas as pd

from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from .env.")

client = genai.Client(api_key=API_KEY)

MODELS = {
    "flash": os.getenv("GEMINI_FLASH_MODEL"),
    "pro": os.getenv("GEMINI_PRO_MODEL"),
}

if not all(MODELS.values()):
    raise RuntimeError("Model IDs missing in .env.")

BUDGETS = {
    "low": 128,
    "standard": 512,
}

TEMPERATURE = 0

# Retry configuration
MAX_RETRIES = 5
BASE_DELAY = 5

os.makedirs("results", exist_ok=True)

benchmark = pd.read_csv("benchmark.csv")

OUTPUT_FILE = "results/responses.csv"

columns = [
    "prompt_id",
    "category",
    "constraint_count",
    "model_name",
    "model_id",
    "budget",
    "max_output_tokens",
    "temperature",
    "response",
    "input_tokens",
    "output_tokens",
    "elapsed_seconds",
    "run_date",
    "status",
    "error",
]

if os.path.exists(OUTPUT_FILE):
    responses = pd.read_csv(OUTPUT_FILE)

    # Ensure expected columns exist
    for col in columns:
        if col not in responses.columns:
            responses[col] = None

    responses = responses[columns]

else:
    responses = pd.DataFrame(columns=columns)


# Only skip combinations that previously succeeded
existing = set()

if not responses.empty:

    successful_rows = responses[
        responses["status"] == "success"
    ]

    for _, row in successful_rows.iterrows():

        existing.add(
            (
                str(row["prompt_id"]),
                str(row["model_name"]),
                str(row["budget"]),
            )
        )


def save_results():
    responses.to_csv(OUTPUT_FILE, index=False)


def run_request(model_id, prompt, max_tokens):

    for attempt in range(MAX_RETRIES):

        try:

            interaction = client.interactions.create(
                model=model_id,
                input=prompt,
                generation_config={
                    "max_output_tokens": max_tokens,
                },
            )

            return interaction

        except Exception as e:

            error_text = str(e).lower()

            retryable = (
                "429" in error_text
                or "503" in error_text
                or "500" in error_text
                or "504" in error_text
                or "resource_exhausted" in error_text
                or "unavailable" in error_text
                or "timeout" in error_text
            )

            if not retryable or attempt == MAX_RETRIES - 1:
                raise

            delay = BASE_DELAY * (2 ** attempt)
            delay += random.uniform(0, 2)

            print(
                f"Temporary error. "
                f"Retrying in {delay:.1f} seconds. "
                f"Attempt {attempt + 1}/{MAX_RETRIES}"
            )

            time.sleep(delay)


for _, row in benchmark.iterrows():

    prompt_id = str(row["prompt_id"])
    category = str(row["category"])
    constraint_count = int(row["constraint_count"])
    prompt = str(row["prompt"])

    for model_name, model_id in MODELS.items():

        for budget_name, max_tokens in BUDGETS.items():

            key = (
                prompt_id,
                model_name,
                budget_name,
            )

            if key in existing:

                print("Already completed:", key)
                continue

            print("\nRunning:", key)

            record = {
                "prompt_id": prompt_id,
                "category": category,
                "constraint_count": constraint_count,
                "model_name": model_name,
                "model_id": model_id,
                "budget": budget_name,
                "max_output_tokens": max_tokens,
                "temperature": TEMPERATURE,
                "response": "",
                "input_tokens": None,
                "output_tokens": None,
                "elapsed_seconds": None,
                "run_date": time.strftime("%Y-%m-%d"),
                "status": "failed",
                "error": "",
            }

            start_time = time.time()

            try:

                result = run_request(
                    model_id=model_id,
                    prompt=prompt,
                    max_tokens=max_tokens,
                )

                record["response"] = (
                    getattr(result, "output_text", None) or ""
                )

                record["status"] = "success"

                usage = getattr(result, "usage", None)

                if usage:

                    record["input_tokens"] = getattr(
                        usage,
                        "total_input_tokens",
                        None,
                    )

                    record["output_tokens"] = getattr(
                        usage,
                        "total_output_tokens",
                        None,
                    )

                # Mark as completed only after successful response
                existing.add(key)

            except Exception as e:

                record["error"] = str(e)

                print("Request failed:", e)

            record["elapsed_seconds"] = round(
                time.time() - start_time,
                3,
            )

            responses = pd.concat(
                [
                    responses,
                    pd.DataFrame([record]),
                ],
                ignore_index=True,
            )

            save_results()

            print(
                "Saved:",
                key,
                "| Status:",
                record["status"],
            )

            # Pause between requests to reduce rate-limit pressure
            time.sleep(12)

print("\nExperiment complete.")
print("Saved to:", OUTPUT_FILE)
