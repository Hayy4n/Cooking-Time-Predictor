"""
CSC211 final project: computes every number in the supplemental report's results
(Tables 1, 4, 5, 6 and the test-set numbers quoted in Sections 4.3, 5 and 6)
from the five prediction files:

    human_eval.csv     human baseline, the 50-recipe human evaluation subset
    symbolic_eval.csv  algorithmic approach (symbolic.py), full test set
    ml_eval.csv        ML approach (ml_inference.py), full test set
    llm_eval.csv       LLM approach (llm_harness.py test v5), full test set
    ground_truth.csv   labels for the full test set

Every file has the columns test_index,minutes. The files are read from eval/
next to this script, or from this script's own folder.

Metrics: MAE (primary) and RMSE (secondary), in minutes. An INVALID LLM answer
is scored as a 719-minute error, the largest error possible on the 1-720 scale.

    python eval.py
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "eval" if (BASE_DIR / "eval" / "ground_truth.csv").exists() else BASE_DIR
INVALID_ERROR = 719
TRAIN_MEDIAN = 40  # median label of the training split (data/train.csv), used as a constant reference
RANGES = [(1, 15), (16, 30), (31, 60), (61, 120), (121, 240), (241, 480), (481, 720)]
TABLE6_IDS = [20, 45, 46, 43, 24]  # row numbers in human_eval.csv
BOOTSTRAP = 10_000
LONG_TEXT_WORDS = 180


def load():
    """One table for the full test set and one for the human subset, in human_eval.csv row order."""
    truth = pd.read_csv(DATA_DIR / "ground_truth.csv")
    full = truth.rename(columns={"minutes": "label"})
    for name, column in (("symbolic_eval.csv", "algorithmic"), ("ml_eval.csv", "ml"), ("llm_eval.csv", "llm")):
        preds = pd.read_csv(DATA_DIR / name, dtype={"minutes": str}).rename(columns={"minutes": column})
        if not preds["test_index"].is_unique or set(preds["test_index"]) != set(full["test_index"]):
            raise SystemExit(f"{name} must have exactly one prediction for every ground_truth.csv row.")
        full = full.merge(preds, on="test_index")
    full["llm_invalid"] = full["llm"] == "INVALID"
    for column in ("algorithmic", "ml", "llm"):
        full[column] = pd.to_numeric(full[column].where(full[column] != "INVALID"))

    human = pd.read_csv(DATA_DIR / "human_eval.csv").rename(columns={"minutes": "human"})
    human["id"] = range(1, len(human) + 1)
    subset = human.merge(full, on="test_index", how="left")
    if subset["label"].isna().any():
        raise SystemExit("Some human_eval.csv rows are not in ground_truth.csv.")
    return full, subset


def signed_errors(frame, column):
    """Prediction minus label; an INVALID answer is a 719-minute error."""
    if column == "constant":
        return TRAIN_MEDIAN - frame["label"]
    error = frame[column] - frame["label"]
    return error.fillna(INVALID_ERROR)


def mae(frame, column):
    return signed_errors(frame, column).abs().mean()


def rmse(frame, column):
    return float(np.sqrt((signed_errors(frame, column) ** 2).mean()))


def bootstrap_difference(frame, a, b, resamples=BOOTSTRAP, seed=0):
    """Paired bootstrap: MAE(a) - MAE(b) and its 95% interval."""
    diff = (signed_errors(frame, a).abs() - signed_errors(frame, b).abs()).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for i in range(resamples):
        means[i] = diff[rng.integers(0, len(diff), len(diff))].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return diff.mean(), low, high


def print_table1(full, subset):
    print("Table 1. Label distribution")
    for name, frame in (("human subset", subset), ("full test set", full)):
        long = (frame["label"] > 240).sum()
        print(f"  {name} (n = {len(frame)}): mean {frame['label'].mean():.2f}, median {frame['label'].median():g}, "
              f"over 4 hours {long} ({100 * long / len(frame):.1f}%)")


def print_table4(full, subset):
    print(f"\nTable 4. Results (minutes): subset n = {len(subset)}, test n = {len(full)}")
    print(f"  {'approach':<20}{'subset MAE':>12}{'subset RMSE':>13}{'test MAE':>10}{'test RMSE':>11}")
    print(f"  {'human':<20}{mae(subset, 'human'):>12.2f}{rmse(subset, 'human'):>13.2f}{'not run':>10}{'not run':>11}")
    for name, column in (("algorithmic", "algorithmic"), ("ML", "ml"), ("LLM", "llm"),
                         (f"constant {TRAIN_MEDIAN} min", "constant")):
        print(f"  {name:<20}{mae(subset, column):>12.2f}{rmse(subset, column):>13.2f}"
              f"{mae(full, column):>10.2f}{rmse(full, column):>11.2f}")
    print(f"  LLM INVALID answers: {subset['llm_invalid'].sum()} of {len(subset)} on the subset, "
          f"{full['llm_invalid'].sum()} of {len(full)} on the test set")


def print_table5(full):
    print("\nTable 5. Full test set MAE by label range (median signed error = prediction - label)")
    print(f"  {'range':<12}{'recipes':>8}{'alg MAE':>9}{'ML MAE':>8}{'ML med':>8}{'LLM MAE':>9}{'LLM med':>9}")
    for low, high in RANGES:
        part = full[full["label"].between(low, high)]
        print(f"  {f'{low} to {high}':<12}{len(part):>8,}{mae(part, 'algorithmic'):>9.1f}{mae(part, 'ml'):>8.1f}"
              f"{signed_errors(part, 'ml').median():>+8.1f}{mae(part, 'llm'):>9.1f}"
              f"{signed_errors(part, 'llm').median():>+9.1f}")
    closer = (signed_errors(full, "llm").abs() < signed_errors(full, "ml").abs()).mean()
    diff, low, high = bootstrap_difference(full, "llm", "ml", resamples=1000)
    print(f"  LLM closer than ML on {100 * closer:.0f}% of test recipes; "
          f"LLM - ML MAE {diff:+.2f} (95% CI {low:+.2f} to {high:+.2f}, 1,000 resamples)")


def print_table6(subset):
    print("\nTable 6. Selected subset recipes (ID = row in human_eval.csv)")
    for recipe_id in TABLE6_IDS:
        row = subset[subset["id"] == recipe_id].iloc[0]
        llm = "INVALID" if row["llm_invalid"] else f"{row['llm']:.0f}"
        print(f"  ID {recipe_id}: label {row['label']}, human {row['human']}, algorithmic {row['algorithmic']:.0f}, "
              f"ML {row['ml']:.0f}, LLM {llm}")
    worst = subset.assign(err=signed_errors(subset, "llm").abs()).nlargest(3, "err")
    print("  largest LLM subset errors: " + ", ".join(
        f"ID {r.id} (label {r.label}, LLM {r.llm:.0f})" for r in worst.itertuples()))


def print_discussion(full, subset):
    print("\nSection 6.2: the human subset")
    for a, b in (("ml", "human"), ("algorithmic", "human"), ("llm", "human"), ("llm", "ml")):
        diff, low, high = bootstrap_difference(subset, a, b)
        print(f"  {a} - {b} MAE {diff:+.2f} (95% CI {low:+.1f} to {high:+.1f}, {BOOTSTRAP:,} resamples)")
    long = subset["label"] > 240
    for column in ("ml", "llm"):
        share = signed_errors(subset[long], column).abs().sum() / signed_errors(subset, column).abs().sum()
        print(f"  {long.sum()} subset recipes over 4 hours: {100 * share:.0f}% of {column} subset error")
    rest = subset[~long]
    print(f"  without them (n = {len(rest)}): human {mae(rest, 'human'):.2f}, ML {mae(rest, 'ml'):.2f}, "
          f"LLM {mae(rest, 'llm'):.2f}")

    print("\nSection 6.3: long recipes on the full test set")
    long = full["label"] > 240
    print(f"  {long.sum():,} recipes over 4 hours ({100 * long.mean():.1f}%)")
    for column in ("ml", "llm"):
        share = signed_errors(full[long], column).abs().sum() / signed_errors(full, column).abs().sum()
        print(f"  {100 * share:.0f}% of the {column} total test error")

    print("\nSection 4.3: short recipes on the full test set")
    short = full[full["label"] <= 60]
    print(f"  {len(short):,} recipes labelled 60 minutes or less: LLM MAE {mae(short, 'llm'):.1f}, "
          f"median signed error {signed_errors(short, 'llm').median():+.1f}")


def print_long_text(full):
    """Section 6.4 needs the step text, which is not in the five csv files; skipped if data/test.csv is absent."""
    path = BASE_DIR / "data" / "test.csv"
    if not path.exists():
        return
    words = pd.read_csv(path, usecols=["index", "steps"]).rename(columns={"index": "test_index"})
    words["words"] = [len(" ".join(ast.literal_eval(steps)).split()) for steps in words["steps"]]
    frame = full.merge(words[["test_index", "words"]], on="test_index")
    long = frame["words"] > LONG_TEXT_WORDS
    print(f"\nSection 6.4: recipes over {LONG_TEXT_WORDS} words of steps: {long.sum():,} ({100 * long.mean():.0f}%)")
    for column in ("ml", "llm"):
        print(f"  {column}: MAE {mae(frame[long], column):.1f} on long recipes, "
              f"{mae(frame[~long], column):.1f} on the rest")


if __name__ == "__main__":
    full, subset = load()
    print_table1(full, subset)
    print_table4(full, subset)
    print_table5(full)
    print_table6(subset)
    print_discussion(full, subset)
    print_long_text(full)
