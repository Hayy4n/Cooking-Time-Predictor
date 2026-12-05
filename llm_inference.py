"""CSC211 final project: LLM inference with our best prompt (v5).

    python llm_inference.py      predict the test sample in one_data_sample.csv

Needs Ollama running locally with gemma4:e4b installed (ollama pull gemma4:e4b),
and the ollama Python package (pip install ollama).

The prompt, model, options (temperature 0, seed 0, num_ctx 8192, num_predict 768,
thinking off) and JSON schema are imported from llm_harness.py, so this sends
exactly what the harness sent for the test run. The model sees only the step
list; the number of steps is the length of that list. The minutes column of the
sample is never read.

Source: written with Claude Code assistance, reusing llm_harness.py.
"""

import csv
from pathlib import Path

import llm_harness

BEST_PROMPT = "v5"
SAMPLE_PATH = Path(__file__).resolve().parent / "one_data_sample.csv"


def predict(raw_steps):
    """raw_steps is the steps column, e.g. "['preheat oven', 'bake 20 minutes']".
    Returns (minutes or None if the reply is unparseable, the raw reply)."""
    prediction, response, _ = llm_harness.predict(BEST_PROMPT, raw_steps)
    return prediction, response.message.content


if __name__ == "__main__":
    with open(SAMPLE_PATH, newline="", encoding="utf-8-sig") as f:
        rows = [row["steps"] for row in csv.DictReader(f)]
    if len(rows) != 1:
        raise SystemExit(f"{SAMPLE_PATH.name} should contain one recipe, found {len(rows)}.")
    print(f"Prompt sent ({BEST_PROMPT}):\n{llm_harness.make_prompt(BEST_PROMPT, rows[0])}\n")
    minutes, raw = predict(rows[0])
    print(f"Raw reply: {raw}")
    print(minutes if minutes is not None else "INVALID")
