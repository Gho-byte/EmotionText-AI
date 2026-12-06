from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from .cleaning import EMOTION_MAPPING

NUM_WORDS = 10_000
MAX_LEN = 42
OOV_TOKEN = "<OOV>"
NUM_CLASSES = 6
SEED = 50


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = SEED,
) -> dict[str, pd.DataFrame]:

    if not 0 < val_size < 1 or not 0 < test_size < 1:
        raise ValueError("test_size et val_size doivent être compris entre 0 et 1.")
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size doit être inférieur à 1.")

    train_df, temp_df = train_test_split(
        df,
        test_size=val_size + test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    test_ratio = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=temp_df["label"],
    )

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def fit_tokenizer(
    train_texts: pd.Series | list[str],
    num_words: int = NUM_WORDS,
    oov_token: str = OOV_TOKEN,
) -> Tokenizer:

    tokenizer = Tokenizer(num_words=num_words, oov_token=oov_token)
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def texts_to_padded_sequences(
    tokenizer: Tokenizer,
    texts: pd.Series | list[str],
    max_len: int = MAX_LEN,
) -> np.ndarray:

    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",
        truncating="post",
    )


def labels_to_one_hot(
    labels: pd.Series | np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:

    labels = np.asarray(labels, dtype="int32")
    return tf.keras.utils.to_categorical(labels, num_classes=num_classes)


def compute_class_weights_dict(
    labels: pd.Series | np.ndarray,
) -> dict[int, float]:

    labels = np.asarray(labels, dtype="int32")
    classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def prepare_datasets(
    df: pd.DataFrame,
    num_words: int = NUM_WORDS,
    max_len: int | None = MAX_LEN,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = SEED,
) -> dict[str, Any]:

    splits = split_data(
        df,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    if max_len is None:
        train_lengths = splits["train"]["text"].str.split().str.len()
        max_len = int(np.ceil(train_lengths.quantile(0.95)))
    max_len = max(1, int(max_len))

    tokenizer = fit_tokenizer(splits["train"]["text"], num_words=num_words)

    X_train = texts_to_padded_sequences(tokenizer, splits["train"]["text"], max_len)
    X_val = texts_to_padded_sequences(tokenizer, splits["val"]["text"], max_len)
    X_test = texts_to_padded_sequences(tokenizer, splits["test"]["text"], max_len)

    y_train = splits["train"]["label"].to_numpy(dtype="int32")
    y_val = splits["val"]["label"].to_numpy(dtype="int32")
    y_test = splits["test"]["label"].to_numpy(dtype="int32")

    return {
        "splits": splits,
        "tokenizer": tokenizer,
        "num_words": num_words,
        "max_len": max_len,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_train_enc": labels_to_one_hot(y_train),
        "y_val_enc": labels_to_one_hot(y_val),
        "y_test_enc": labels_to_one_hot(y_test),
        "class_weights": compute_class_weights_dict(y_train),
    }


def save_preprocessing_artifacts(
    tokenizer: Tokenizer,
    max_len: int,
    output_dir: str | Path,
    num_words: int = NUM_WORDS,
) -> dict[str, str]:

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = output_dir / "tokenizer.pkl"
    config_path = output_dir / "preprocessing_config.json"

    joblib.dump(tokenizer, tokenizer_path)
    config = {
        "num_words": int(num_words),
        "max_len": int(max_len),
        "oov_token": OOV_TOKEN,
        "num_classes": NUM_CLASSES,
        "emotions": {str(key): value for key, value in EMOTION_MAPPING.items()},
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "tokenizer": str(tokenizer_path),
        "config": str(config_path),
    }


def save_prepared_arrays(
    prepared: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Sauvegarde les tableaux préparés dans un fichier ``.npz`` compressé."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=prepared["X_train"],
        X_val=prepared["X_val"],
        X_test=prepared["X_test"],
        y_train=prepared["y_train"],
        y_val=prepared["y_val"],
        y_test=prepared["y_test"],
        y_train_enc=prepared["y_train_enc"],
        y_val_enc=prepared["y_val_enc"],
        y_test_enc=prepared["y_test_enc"],
    )
    return output_path
