import ast
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "one_data_sample.csv"

# A duration is a number, a range, or a fixed phrase, followed by a time unit.
# Longer phrases come first so "half an hour" is not also read as "an hour".
UNIT = r"(?:hours?|hrs?|minutes?|mins?)"
# Spelled out amounts common in recipes. Longer forms first (forty-five before forty).
WORD_NUM = (
    r"(?:forty[\s-]?five|twenty[\s-]?five|twenty|thirty|forty|fifty|sixty|ninety|"
    r"thirteen|fourteen|fifteen|eleven|twelve|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|"
    r"a\s+couple(?:\s+of)?)"
)
WORD_VALUES = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "twenty": 20,
    "twenty five": 25,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "forty five": 45,
    "forty-five": 45,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
    "couple": 2,
    "a couple": 2,
    "a couple of": 2,
}
DURATION = re.compile(
    rf"""
    \bhalf\s+an?\s+hours?\b
    | \ban?\s+hours?\s+and\s+a\s+half\b
    | \b{WORD_NUM}\s+and\s+a\s+half\s+{UNIT}\b
    | \ban?\s+hours?\b
    | \ba\s+few\s+minutes?\b
    | \bovernight\b
    | \b{WORD_NUM}\s+{UNIT}\b
    | \b\d+\s+\d+\s*/\s*\d+\s*{UNIT}\b
    | \b\d+\s*/\s*\d+\s*{UNIT}\b
    | \b\d+(?:\.\d+)?\s*(?:-\s*|\bto\s+)\d+(?:\.\d+)?\s*{UNIT}\b
    | \b\d+(?:\.\d+)?\s*{UNIT}\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def parse_steps(steps_raw):
    """Turn the stored list text into separate step strings."""
    try:
        steps = ast.literal_eval(steps_raw)
    except (ValueError, SyntaxError):
        return ["" if pd.isna(steps_raw) else str(steps_raw)]
    if isinstance(steps, list):
        return [str(step) for step in steps]
    return [str(steps_raw)]


def parse_word_number(raw):
    """Turn a spelled-out amount into a float, or None if unknown."""
    key = re.sub(r"\s+", " ", raw.lower().strip())
    if key in WORD_VALUES:
        return float(WORD_VALUES[key])
    return None


def to_minutes(phrase):
    """Convert one matched phrase into a number of minutes."""
    text = phrase.lower().strip()
    if text == "overnight":
        return 480
    if text.startswith("half"):
        return 30
    if text.startswith("a few"):
        return 5
    if re.fullmatch(r"an?\s+hours?\s+and\s+a\s+half", text):
        return 90
    if re.fullmatch(r"an?\s+hours?", text):
        return 60

    scale = 60 if re.search(r"hour|\bhr", text) else 1
    word_half = re.fullmatch(
        rf"({WORD_NUM})\s+and\s+a\s+half\s+{UNIT}", text, re.IGNORECASE
    )
    if word_half:
        amount = parse_word_number(word_half.group(1))
        if amount is not None:
            return (amount + 0.5) * scale
    word_only = re.fullmatch(rf"({WORD_NUM})\s+{UNIT}", text, re.IGNORECASE)
    if word_only:
        amount = parse_word_number(word_only.group(1))
        if amount is not None:
            return amount * scale

    mixed = re.search(r"(\d+)\s+(\d+)\s*/\s*(\d+)", text)
    if mixed:
        whole = int(mixed.group(1))
        fraction = int(mixed.group(2)) / int(mixed.group(3))
        return (whole + fraction) * scale
    fraction = re.search(r"(\d+)\s*/\s*(\d+)", text)
    if fraction:
        return (int(fraction.group(1)) / int(fraction.group(2))) * scale
    numbers = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]
    # A range such as "20-25 minutes" uses the midpoint. One number is used as-is.
    return (sum(numbers) / len(numbers)) * scale


def predict_minutes(steps_raw, n_steps):
    """Sum the durations written in the steps.

    If a step list never states a duration, allow 5 minutes per step,
    and at least 10 minutes. That fallback still looks at the input.
    """
    steps = parse_steps(steps_raw)
    found = [to_minutes(match.group(0)) for match in DURATION.finditer(" ".join(steps))]
    if found:
        return max(1, int(round(sum(found))))
    count = len(steps) if pd.isna(n_steps) else int(n_steps)
    return max(10, 5 * count)


def predict_sample(path=SAMPLE_PATH):
    """Predict the one submitted test recipe. The minutes column is not read."""
    sample = pd.read_csv(path, usecols=["n_steps", "steps"])
    if len(sample) != 1:
        raise SystemExit(f"{path.name} should contain one recipe, found {len(sample)}.")
    row = sample.iloc[0]
    return predict_minutes(row["steps"], row["n_steps"])


if __name__ == "__main__":
    print(predict_sample())
