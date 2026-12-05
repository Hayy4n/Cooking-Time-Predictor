"""CSC211 final project (ml_train.py): frozen MiniLM text encoder + Dense regressor for cooking time.

Source: written with OpenAI Codex assistance. Review and understand this code
before submitting it, and acknowledge that assistance in your submission.
References:
https://keras.io/keras_hub/api/base_classes/text_embedder/
https://keras.io/api/callbacks/early_stopping/
https://keras.io/guides/serialization_and_saving/

Pipeline
--------
1. Freeze MiniLM; embed each recipe's step text (384-d).
2. Append log1p(n_steps) as one numeric feature.
3. Train a Dense head on log1p(minutes) (log-target).
4. Convert predictions with expm1; score MAE/RMSE in real minutes.

Tuning grid: hidden units x dropout x loss, each run with early stopping and
ReduceLROnPlateau. The frozen-encoder features are cached in
models/cooking_time/cache/, so only the first run encodes; later runs train
the Dense head only. Use --refresh-cache after changing recipe_text().

Runs on the TensorFlow backend on the CPU. Our final model was trained with
ml_train_gpu.py, a local launcher that runs this same code on the PyTorch
backend on an NVIDIA GPU; the model, data and hyperparameters are identical.

Writes to models/cooking_time/: model.keras (the trained Dense head, the
weight file ml_inference.py loads), metadata.json, tuning.csv, and one
history_*.json and training_curve_*.png per run. Training reads only
data/train_only.csv and data/val.csv, never the test set.

Train:   python ml_train.py train
Predict: python ml_inference.py
"""

import argparse
import ast
import csv
import json
import math
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "cooking_time"
CACHE_DIR = MODEL_DIR / "cache"
# On Windows, keras_hub remote downloads break on backslash paths, so we
# snapshot the Hugging Face preset locally and embed with the Python tokenizer.
PRESET = "all_minilm_l6_v2_en"
HF_REPO = "keras/all_minilm_l6_v2_en"
SEED = 42
FEATURE_COLUMNS = ["index", "steps", "n_steps"]


def read_recipes(path, labelled=False):
    """Keep only model inputs and, for training, the target minutes."""
    if not path.is_file():
        raise ValueError(f"Missing {path}. Restore your original Lab 2-3 data first.")
    columns = FEATURE_COLUMNS + (["minutes"] if labelled else [])
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        rows = [{column: row[column] for column in columns} for row in reader]
    if not rows:
        raise ValueError(f"{path.name} contains no recipes.")
    return rows


def recipe_text(row):
    """Build the text MiniLM embeds: step count + step instructions."""
    raw = row["steps"] or ""
    try:
        steps = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        steps = raw
    if isinstance(steps, list):
        text = " ".join(str(step) for step in steps)
        count = row["n_steps"] or len(steps)
    else:
        text = str(steps)
        count = row["n_steps"] or 1
    return f"Number of steps: {count}. Instructions: {' '.join(text.split())}"


def load_training_data():
    """Load the Lab 5 split; never re-split here and never touch the test set."""
    training_path = BASE_DIR / "data" / "train_only.csv"
    validation_path = BASE_DIR / "data" / "val.csv"
    if not training_path.is_file() or not validation_path.is_file():
        raise ValueError(
            "Missing data/train_only.csv or data/val.csv. "
            "Run python split_train_validation.py first."
        )
    training = read_recipes(training_path, labelled=True)
    validation = read_recipes(validation_path, labelled=True)
    if {row["index"] for row in training} & {row["index"] for row in validation}:
        raise ValueError("Training and validation recipe IDs overlap. Recreate the split.")
    return training, validation


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_ml_libraries():
    """Import TensorFlow/Keras only when train/predict actually runs."""
    # setdefault: ml_train_gpu.py sets "torch" before this runs.
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    try:
        import keras
        import keras_hub
        import numpy as np
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ValueError(
            "Install the ML dependencies with: python -m pip install -r requirements-ml.txt"
        ) from error
    return keras, keras_hub, np, snapshot_download


def resolve_preset_dir(snapshot_download, preset=None):
    """Use a local encoder directory if given; otherwise download the HF preset."""
    if preset is not None:
        path = Path(preset)
        if path.is_dir():
            return str(path)
    print(f"Downloading pretrained preset {HF_REPO} from Hugging Face...")
    return snapshot_download(HF_REPO)


def load_encoder(keras_hub, snapshot_download, sequence_length, preset=None):
    """Load MiniLM and freeze it (only the Dense head will be trained)."""
    preset_dir = resolve_preset_dir(snapshot_download, preset)
    preprocessor = keras_hub.models.BertTextEmbedderPreprocessor.from_preset(
        preset_dir, sequence_length=sequence_length
    )
    encoder = keras_hub.models.BertTextEmbedder.from_preset(
        preset_dir, preprocessor=preprocessor
    )
    encoder.trainable = False
    return encoder


def encode_texts(encoder, rows, batch_size, np):
    """Embed recipe text with frozen MiniLM.

    Preprocess in Python, then predict_on_batch, because tensorflow-text is
    unavailable for Python 3.13 on Windows.
    """
    import keras

    batches = []
    preprocessor = encoder.preprocessor
    if preprocessor is None:
        raise ValueError("Encoder is missing its preprocessor.")
    encoder.preprocessor = None
    print(f"Encoding {len(rows)} recipes...")
    try:
        for start in range(0, len(rows), batch_size):
            texts = [recipe_text(row) for row in rows[start:start + batch_size]]
            # convert_to_numpy works for TensorFlow and for torch GPU tensors.
            tokens = {
                key: keras.ops.convert_to_numpy(value)
                for key, value in preprocessor(texts).items()
            }
            batches.append(keras.ops.convert_to_numpy(encoder.predict_on_batch(tokens)))
            if (start // batch_size) % 50 == 0:
                print(f"  encoded {min(start + batch_size, len(rows))}/{len(rows)}")
    finally:
        encoder.preprocessor = preprocessor
    return np.concatenate(batches, axis=0).astype("float32")


def step_counts(rows, np):
    """Read n_steps; if missing, count items in the steps list."""
    counts = []
    for row in rows:
        raw = row.get("n_steps")
        if raw not in (None, ""):
            counts.append(float(raw))
            continue
        try:
            steps = ast.literal_eval(row["steps"] or "")
        except (ValueError, SyntaxError):
            steps = None
        counts.append(float(len(steps)) if isinstance(steps, list) else 1.0)
    values = np.asarray(counts, dtype="float32")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("n_steps must be finite and nonnegative.")
    return values


def build_features(encoder, rows, batch_size, np):
    """Model input = MiniLM embedding concatenated with log1p(n_steps)."""
    text = encode_texts(encoder, rows, batch_size, np)
    steps = np.log1p(step_counts(rows, np)).reshape(-1, 1)
    return np.concatenate([text, steps], axis=1).astype("float32")


def cached_features(get_encoder, rows, args, np, name):
    """Load features from the cache if they match these recipe IDs; else encode.

    The encoder is frozen, so its embeddings never change between tuning runs.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}_{PRESET}_len{args.sequence_length}.npz"
    ids = np.array([row["index"] for row in rows])
    if path.is_file() and not args.refresh_cache:
        with np.load(path) as data:
            if np.array_equal(data["ids"], ids):
                print(f"Loaded cached {name} features from {path.name}")
                return data["features"]
        print(f"Cached {name} features do not match the current split; re-encoding.")
    features = build_features(get_encoder(), rows, args.batch_size, np)
    np.savez(path, ids=ids, features=features)
    return features


def target_minutes(rows, np):
    values = np.array([float(row["minutes"]) for row in rows], dtype="float32")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Training minutes must be finite and strictly positive.")
    return values


def predict_minutes(model, features, np):
    """Dense head outputs log1p(minutes); convert back to minutes."""
    log_pred = np.asarray(model.predict(features, batch_size=256, verbose=0)).reshape(-1)
    values = np.expm1(log_pred)
    if not np.isfinite(values).all():
        raise ValueError("The model produced non-finite predictions. Check training.")
    return np.maximum(0.0, values)


def minutes_mae_metric(keras):
    """Report MAE in real minutes while training on log-minutes.

    Flatten both sides first. Otherwise a (batch,) label and (batch, 1)
    prediction broadcast into a (batch, batch) matrix and the metric is wrong.
    """

    def minutes_mae(y_true, y_pred):
        y_true = keras.ops.reshape(y_true, (-1,))
        y_pred = keras.ops.reshape(y_pred, (-1,))
        return keras.ops.mean(
            keras.ops.abs(keras.ops.expm1(y_true) - keras.ops.expm1(y_pred))
        )

    minutes_mae.__name__ = "minutes_mae"
    return minutes_mae


LOSS_LABELS = {
    "mse": "MSE (log-minutes squared)",
    "mae": "MAE (log-minutes)",
    "huber": "Huber (log-minutes)",
}


def run_name(units, dropout, loss):
    return f"u{units}_d{dropout:g}_{loss}"


def save_training_curve(history, units, dropout, loss, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, label in zip(
        axes,
        ["loss", "minutes_mae"],
        [LOSS_LABELS[loss], "MAE (minutes)"],
    ):
        epochs = range(1, len(history.history[metric]) + 1)
        axis.plot(epochs, history.history[metric], label="Training")
        axis.plot(epochs, history.history[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Epoch", ylabel=label)
        axis.legend()
    fig.suptitle(
        f"Frozen MiniLM + log1p(n_steps): {units} units, dropout {dropout:g}, "
        f"{loss} loss, log-target"
    )
    fig.tight_layout()
    fig.savefig(MODEL_DIR / f"training_curve_{run_name(units, dropout, loss)}.png", dpi=150)
    plt.close(fig)


def train(args):
    """Fit on train_only.csv, tune on val.csv. Does not read the test set."""
    training, validation = load_training_data()
    keras, keras_hub, np, snapshot_download = load_ml_libraries()
    keras.utils.set_random_seed(SEED)

    y_train = target_minutes(training, np)
    y_val = target_minutes(validation, np)
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Training: {len(training)}; validation: {len(validation)}")
    print(f"First model input: {recipe_text(training[0])[:400]}")
    print(
        f"Training minutes: min={y_train.min()}, median={np.median(y_train)}, "
        f"max={y_train.max()}"
    )

    loaded = {}

    def get_encoder():
        # Load MiniLM only if a cache miss or a missing encoder/ folder needs it.
        if "encoder" not in loaded:
            loaded["encoder"] = load_encoder(
                keras_hub, snapshot_download, args.sequence_length
            )
        return loaded["encoder"]

    x_train = cached_features(get_encoder, training, args, np, "train_only")
    x_val = cached_features(get_encoder, validation, args, np, "val")
    encoder_dir = MODEL_DIR / "encoder"
    if "encoder" in loaded or not encoder_dir.is_dir():
        get_encoder().save_to_preset(str(encoder_dir))
    print(f"Feature shape: train {x_train.shape}, val {x_val.shape}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline_mae = float(np.mean(np.abs(y_val - np.median(y_train))))
    print(f"Training-median baseline validation MAE: {baseline_mae:.2f} minutes")

    metric = minutes_mae_metric(keras)
    results = []
    best_score = math.inf

    grid = [
        (units, dropout, loss)
        for loss in args.loss
        for units in args.hidden_units
        for dropout in args.dropout
    ]
    for run, (units, dropout, loss) in enumerate(grid, start=1):
        name = run_name(units, dropout, loss)
        print(f"\n=== Run {run}/{len(grid)}: {name} ===")
        keras.utils.set_random_seed(SEED)
        layers = [
            keras.layers.Input(shape=(x_train.shape[1],)),
            keras.layers.Dense(units, activation="relu"),
        ]
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout))
        layers.append(keras.layers.Dense(
            1,
            bias_initializer=keras.initializers.Constant(float(np.median(y_train_log))),
        ))
        model = keras.Sequential(layers)
        model.compile(
            optimizer=keras.optimizers.Adam(args.learning_rate),
            loss=loss,
            metrics=[metric],
        )
        history = model.fit(
            x_train, y_train_log,
            validation_data=(x_val, y_val_log),
            epochs=args.epochs,
            batch_size=256,
            callbacks=[
                # Halve the step size when validation stalls: smoother curve.
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_minutes_mae",
                    mode="min",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-5,
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_minutes_mae",
                    mode="min",
                    patience=8,
                    restore_best_weights=True,
                ),
            ],
            verbose=2,
        )

        prediction = predict_minutes(model, x_val, np)
        score = float(np.mean(np.abs(y_val - prediction)))
        rmse = float(np.sqrt(np.mean((y_val - prediction) ** 2)))
        val_curve = history.history["val_minutes_mae"]
        best_epoch = int(np.argmin(val_curve)) + 1
        results.append({
            "hidden_units": units,
            "dropout": dropout,
            "loss": loss,
            "best_epoch": best_epoch,
            "epochs_run": len(val_curve),
            "validation_mae_minutes": score,
            "validation_rmse_minutes": rmse,
        })
        print(f"{name}: val MAE={score:.2f}, val RMSE={rmse:.2f} (best epoch {best_epoch})")

        # Lists of floats; the learning-rate entry may be a numpy scalar.
        history_json = {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
        (MODEL_DIR / f"history_{name}.json").write_text(
            json.dumps(history_json, indent=2), encoding="utf-8"
        )
        save_training_curve(history, units, dropout, loss, plt)

        if score < best_score:
            best_score = score
            model.save(str(MODEL_DIR / "model.keras"))
            metadata = {
                "preset": PRESET,
                "keras_backend": keras.backend.backend(),
                "sequence_length": args.sequence_length,
                "hidden_units": units,
                "dropout": dropout,
                "loss": loss,
                "learning_rate": args.learning_rate,
                "lr_schedule": "ReduceLROnPlateau(val_minutes_mae, factor=0.5, patience=3)",
                "best_epoch": best_epoch,
                "validation_mae_minutes": score,
                "validation_rmse_minutes": rmse,
                "median_baseline_mae_minutes": baseline_mae,
                "seed": SEED,
                "training_rows": len(training),
                "validation_rows": len(validation),
                "features": "minilm_embedding + log1p(n_steps)",
                "target": "log1p(minutes)",
                "postprocessing": "expm1 then clip negatives to zero",
            }
            (MODEL_DIR / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    write_csv(MODEL_DIR / "tuning.csv", list(results[0]), results)
    print("\nAll runs, best first:")
    for row in sorted(results, key=lambda row: row["validation_mae_minutes"]):
        print(
            f"  {run_name(row['hidden_units'], row['dropout'], row['loss']):<18} "
            f"MAE {row['validation_mae_minutes']:6.2f}  "
            f"RMSE {row['validation_rmse_minutes']:6.2f}  "
            f"best epoch {row['best_epoch']}"
        )
    print(f"Best validation MAE: {best_score:.2f} minutes; saved to {MODEL_DIR}")
    print("Run ml_inference.py only after committing to this model.")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def dropout_rate(value):
    number = float(value)
    if not 0.0 <= number < 1.0:
        raise argparse.ArgumentTypeError("Dropout must be in [0, 1).")
    return number


def main(default_batch_size=32):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="Train on train_only.csv; validate on val.csv.")
    training.add_argument("--hidden-units", nargs="+", type=positive_int, default=[32, 128])
    training.add_argument("--dropout", nargs="+", type=dropout_rate, default=[0.0, 0.2, 0.4])
    training.add_argument(
        "--loss", nargs="+", choices=sorted(LOSS_LABELS), default=["mse", "mae"],
        help="Loss on log1p(minutes). MAE targets the median, which suits MAE scoring.",
    )
    training.add_argument("--learning-rate", type=float, default=1e-3)
    training.add_argument(
        "--refresh-cache", action="store_true",
        help="Re-encode recipes instead of loading cached features.",
    )
    training.add_argument("--epochs", type=positive_int, default=100)
    training.add_argument(
        "--sequence-length",
        type=positive_int,
        choices=range(8, 513),
        default=256,
        metavar="8..512",
    )
    training.add_argument("--batch-size", type=positive_int, default=default_batch_size)

    args = parser.parse_args()
    if args.command == "train":
        args.hidden_units = sorted(set(args.hidden_units))
        args.dropout = sorted(set(args.dropout))
        args.loss = list(dict.fromkeys(args.loss))
        if args.learning_rate <= 0:
            parser.error("--learning-rate must be positive.")
    try:
        train(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
