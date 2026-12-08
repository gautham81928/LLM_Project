
import os
import time
import random
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("ANTHROPIC_API_KEY")

if not API_KEY:
    raise RuntimeError("ANTHROPIC_API_KEY is missing from .env.")

client = Anthropic(
    api_key=API_KEY,
    max_retries=0,
)

MODELS = {
    "haiku": os.getenv("CLAUDE_HAIKU_MODEL", "claude-haiku-5-5"),
    "sonnet": os.getenv("CLAUDE_SONNET_MODEL", "claude-sonnet-5-5"),
}

BUDGETS = {
    "low": 128,
    "standard": 512,
}

TEMPERATURE = None

# Retry configuration
MAX_RETRIES = 5
BASE_DELAY = 5

os.makedirs(BASE_DIR / "results", exist_ok=True)

benchmark = pd.read_csv(BASE_DIR / "benchmark.csv")

OUTPUT_FILE = BASE_DIR / "results" / "claude_responses.csv"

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
                str(row["model_id"]),
                str(row["budget"]),
            )
        )


def save_results():
    responses.to_csv(OUTPUT_FILE, index=False)


def run_request(model_id, prompt, max_tokens):

    for attempt in range(MAX_RETRIES):

        try:

            result = client.messages.create(
                model=model_id,
                max_tokens=max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            return result

        except Exception as e:

            error_text = str(e).lower()
            status_code = getattr(e, "status_code", None)

            retryable = (
                status_code in (408, 429, 500, 502, 503, 504, 529)
                or "resource_exhausted" in error_text
                or "unavailable" in error_text
                or "timeout" in error_text
                or "overloaded" in error_text
                or "connection" in error_text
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
                model_id,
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

                # Extract Claude's text response
                record["response"] = "".join(
                    block.text
                    for block in result.content
                    if block.type == "text"
                )

                # Extract token usage
                usage = getattr(result, "usage", None)

                if usage:

                    record["input_tokens"] = getattr(
                        usage,
                        "input_tokens",
                        None,
                    )

                    record["output_tokens"] = getattr(
                        usage,
                        "output_tokens",
                        None,
                    )

                record["status"] = "success"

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
