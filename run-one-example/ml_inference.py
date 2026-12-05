"""CSC211 final project: ML inference (frozen MiniLM encoder + trained Dense head).

    python ml_inference.py          predict the test sample in one_data_sample.csv
    python ml_inference.py test     predict all of data/test.csv once, and write eval/ml_eval.csv

Weights:
  * Encoder: the pretrained all-MiniLM-L6-v2 preset, loaded from the KerasHub
    preset on Hugging Face (keras/all_minilm_l6_v2_en). It is frozen, so these
    are the published weights. If a local copy exists in
    models/cooking_time/encoder/ it is used instead of downloading.
  * Dense head: model.keras, the only weights we trained (49,537 parameters).
    It is read from this folder, or from models/cooking_time/.

The features and preprocessing come from ml_train.py, so inference sees the
recipe exactly as training did: "Number of steps: N. Instructions: <steps>",
embedded by MiniLM (cut at 256 tokens), plus log1p(n_steps). The head predicts
log1p(minutes); we apply expm1 and clip at 0.

The submitted ml_eval.csv was written by this pipeline on the GPU (PyTorch
backend). Re-running it on the CPU (TensorFlow) gives the same predictions up to
float rounding: on 200 test recipes the largest difference was 0.26 minutes.

Source: written with Claude Code assistance, reusing ml_train.py.
"""

import csv
import json
import sys
from pathlib import Path

import ml_train

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "one_data_sample.csv"
OUTPUT_PATH = BASE_DIR / "eval" / "ml_eval.csv"


def find_model():
    for path in (BASE_DIR / "model.keras", ml_train.MODEL_DIR / "model.keras"):
        if path.is_file():
            return path
    raise SystemExit("model.keras not found next to this script or in models/cooking_time/.")


def load():
    """Load the frozen encoder and the trained head once."""
    keras, keras_hub, np, snapshot_download = ml_train.load_ml_libraries()
    sequence_length = 256
    metadata = ml_train.MODEL_DIR / "metadata.json"
    if metadata.is_file():
        sequence_length = int(json.loads(metadata.read_text(encoding="utf-8"))["sequence_length"])
    encoder = ml_train.load_encoder(keras_hub, snapshot_download, sequence_length,
                                    preset=ml_train.MODEL_DIR / "encoder")
    head = keras.models.load_model(str(find_model()), compile=False)
    return encoder, head, np


def predict(rows, encoder, head, np, batch_size=32):
    """rows: dicts with "steps" (the list as text) and "n_steps". Returns minutes."""
    features = ml_train.build_features(encoder, rows, batch_size, np)
    return ml_train.predict_minutes(head, features, np)


def read_rows(path):
    """Read only the model inputs (steps, n_steps), never the minutes label."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    key = "test_index" if "test_index" in rows[0] else "index"
    return [{"index": row[key], "steps": row["steps"], "n_steps": row["n_steps"]} for row in rows]


def predict_sample():
    rows = read_rows(SAMPLE_PATH)
    if len(rows) != 1:
        raise SystemExit(f"{SAMPLE_PATH.name} should contain one recipe, found {len(rows)}.")
    encoder, head, np = load()
    return round(float(predict(rows, encoder, head, np)[0]), 2)


def predict_test_set():
    """Run once, after the model was chosen on validation. Writes test_index,minutes."""
    rows = read_rows(BASE_DIR / "data" / "test.csv")
    encoder, head, np = load()
    values = predict(rows, encoder, head, np)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "minutes"])
        writer.writerows((row["index"], float(value)) for row, value in zip(rows, values))
    print(f"Wrote {len(rows)} predictions to {OUTPUT_PATH}. Score them with eval.py.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        predict_test_set()
    else:
        print(predict_sample())
