from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# Réduit les logs inutiles de TensorFlow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Permet d'exécuter le script avec ``python src/train.py``.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import EMOTION_MAPPING, clean_text, load_and_clean_data
from src.preprocessing import (
    MAX_LEN,
    NUM_CLASSES,
    NUM_WORDS,
    SEED,
    prepare_datasets,
    save_prepared_arrays,
    save_preprocessing_artifacts,
)

# Chemins par défaut du projet.
DEFAULT_RAW_PATH = ROOT / "Data" / "Raw" / "raw_data.parquet"
DEFAULT_PROCESSED_PATH = ROOT / "Data" / "Processed" / "cleaned_data.parquet"
DEFAULT_MODELS_DIR = ROOT / "Models"
DEFAULT_CONFUSION_DIR = ROOT / "ConfusionMatrices"
DEFAULT_PLOTS_DIR = ROOT / "Plots"

EMOTION_NAMES = [EMOTION_MAPPING[index] for index in range(NUM_CLASSES)]


# ---------------------------------------------------------------------------
# Reproductibilité
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Fixe les graines Python, NumPy et TensorFlow."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------
def build_simple_rnn(
    max_len: int = MAX_LEN,
    num_words: int = NUM_WORDS,
) -> tf.keras.Model:
    """Construit le SimpleRNN du notebook d'origine."""

    inputs = tf.keras.layers.Input(shape=(max_len,), dtype=tf.int32)

    x = tf.keras.layers.Embedding(input_dim=num_words, output_dim=128)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.SimpleRNN(128, return_sequences=True, dropout=0.2)(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.SimpleRNN(128, return_sequences=False, dropout=0.2)(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Dense(32, activation="elu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="SimpleRNN")


def build_lstm(
    max_len: int = MAX_LEN,
    num_words: int = NUM_WORDS,
) -> tf.keras.Model:
    """Construit le LSTM du notebook d'origine.

    Le notebook appliquait ``Flatten`` après un LSTM qui retourne toute la
    séquence. Ce choix est conservé pour rester fidèle au modèle d'origine,
    même s'il produit une couche Dense plus volumineuse qu'un LSTM classique.
    """

    inputs = tf.keras.layers.Input(shape=(max_len,), dtype=tf.int32)

    x = tf.keras.layers.Embedding(input_dim=num_words, output_dim=128)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.LSTM(128, return_sequences=True, dropout=0.2)(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(32, activation="elu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="LSTM")


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> None:
    """Compile un modèle pour une classification multi-classes."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_dir: str | Path,
    filename: str,
) -> dict[str, float]:
    """Calcule les métriques, affiche le rapport et sauvegarde la matrice."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"F1 macro       : {f1_macro:.4f}")
    print(f"F1 pondéré     : {f1_weighted:.4f}")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=EMOTION_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_NAMES,
        yticklabels=EMOTION_NAMES,
    )
    plt.title(title)
    plt.xlabel("Prédiction")
    plt.ylabel("Vérité terrain")
    plt.tight_layout()
    plt.savefig(output_dir / f"{filename}.png", dpi=150)
    plt.close()

    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
    }


def plot_history(
    history: tf.keras.callbacks.History,
    title: str,
    output_path: str | Path,
) -> None:
    """Trace les courbes de loss et d'accuracy."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_dict = history.history

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(history_dict.get("loss", []), label="train")
    axes[0].plot(history_dict.get("val_loss", []), label="validation")
    axes[0].set_title(f"{title} — perte")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_dict.get("accuracy", []), label="train")
    axes[1].plot(history_dict.get("val_accuracy", []), label="validation")
    axes[1].set_title(f"{title} — accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Baseline classique
# ---------------------------------------------------------------------------
def train_baseline(
    train_texts: pd.Series,
    y_train: np.ndarray,
    val_texts: pd.Series,
    y_val: np.ndarray,
    test_texts: pd.Series,
    y_test: np.ndarray,
    models_dir: str | Path,
    confusion_dir: str | Path,
) -> dict[str, Any]:
    """Entraîne TF-IDF + régression logistique et l'évalue."""

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Baseline] Vectorisation TF-IDF...")
    vectorizer = TfidfVectorizer(dtype=np.float32)
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)
    print(f"[Baseline] Dimensions TF-IDF : {X_train.shape}")

    print("[Baseline] Entraînement de la régression logistique...")
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )
    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    val_metrics = evaluate_predictions(
        y_val,
        y_val_pred,
        "Baseline — validation",
        confusion_dir,
        "Baseline_validation",
    )
    test_metrics = evaluate_predictions(
        y_test,
        y_test_pred,
        "Baseline — test",
        confusion_dir,
        "Baseline_test",
    )

    joblib.dump(model, models_dir / "LogisticModel.pkl")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")

    return {
        "model": model,
        "vectorizer": vectorizer,
        "val": val_metrics,
        "test": test_metrics,
    }


# ---------------------------------------------------------------------------
# Modèles récurrents
# ---------------------------------------------------------------------------
def train_recurrent_model(
    kind: str,
    prepared: dict[str, Any],
    models_dir: str | Path,
    epochs: int = 5,
    batch_size: int = 2048,
    learning_rate: float = 1e-3,
    plot_dir: str | Path = DEFAULT_PLOTS_DIR,
    confusion_dir: str | Path = DEFAULT_CONFUSION_DIR,
) -> dict[str, Any]:
    """Entraîne un SimpleRNN ou un LSTM avec checkpoints et early stopping."""

    kind = kind.lower()
    if kind not in {"simplernn", "lstm"}:
        raise ValueError("kind doit valoir 'simplernn' ou 'lstm'.")

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    display_name = "SimpleRNN" if kind == "simplernn" else "LSTM"
    model_path = models_dir / f"{display_name}.keras"

    print(f"\n[{display_name}] Construction du modèle...")
    if kind == "simplernn":
        model = build_simple_rnn(prepared["max_len"], prepared["num_words"])
    else:
        model = build_lstm(prepared["max_len"], prepared["num_words"])
    compile_model(model, learning_rate=learning_rate)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"[{display_name}] Entraînement...")
    start = time.time()
    history = model.fit(
        prepared["X_train"],
        prepared["y_train_enc"],
        validation_data=(prepared["X_val"], prepared["y_val_enc"]),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=prepared["class_weights"],
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - start
    print(f"[{display_name}] Durée d'entraînement : {elapsed:.1f} s")

    # Le checkpoint contient les meilleurs poids ; on sauvegarde aussi l'état
    # restauré par EarlyStopping pour garantir la cohérence du fichier.
    model.save(model_path)

    plot_history(
        history,
        display_name,
        Path(plot_dir) / f"{display_name}_learning_curves.png",
    )

    y_val_pred = model.predict(prepared["X_val"], verbose=0).argmax(axis=1)
    y_test_pred = model.predict(prepared["X_test"], verbose=0).argmax(axis=1)

    val_metrics = evaluate_predictions(
        prepared["y_val"],
        y_val_pred,
        f"{display_name} — validation",
        confusion_dir,
        f"{display_name}_validation",
    )
    test_metrics = evaluate_predictions(
        prepared["y_test"],
        y_test_pred,
        f"{display_name} — test",
        confusion_dir,
        f"{display_name}_test",
    )

    return {
        "model": model,
        "history": history,
        "elapsed_seconds": float(elapsed),
        "val": val_metrics,
        "test": test_metrics,
        "model_path": str(model_path),
    }


# ---------------------------------------------------------------------------
# Prédiction
# ---------------------------------------------------------------------------
def load_prediction_artifacts(
    model_path: str | Path = DEFAULT_MODELS_DIR / "LSTM.keras",
    tokenizer_path: str | Path = DEFAULT_MODELS_DIR / "tokenizer.pkl",
    config_path: str | Path = DEFAULT_MODELS_DIR / "preprocessing_config.json",
) -> tuple[tf.keras.Model, Any, int]:
    """Charge le modèle, le Tokenizer et ``max_len`` depuis ``Models/``."""

    model_path = Path(model_path)
    tokenizer_path = Path(tokenizer_path)
    config_path = Path(config_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}. Lance d'abord `python src/train.py`."
        )
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer introuvable : {tokenizer_path}. Lance d'abord `python src/train.py`."
        )

    model = tf.keras.models.load_model(model_path)
    tokenizer = joblib.load(tokenizer_path)

    max_len = MAX_LEN
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        max_len = int(config.get("max_len", MAX_LEN))

    return model, tokenizer, max_len


def predict_text(
    text: Any,
    model: tf.keras.Model | None = None,
    tokenizer: Any | None = None,
    max_len: int | None = None,
) -> tuple[str, dict[str, float]]:
    """Prédit l'émotion d'un texte et renvoie les 6 probabilités.

    Parameters
    ----------
    text:
        Message brut. Les valeurs ``None``, vides ou non textuelles lèvent une
        ``ValueError`` avec un message explicite.
    model, tokenizer, max_len:
        Artefacts déjà chargés. S'ils sont omis, ils sont lus depuis ``Models/``.

    Returns
    -------
    tuple[str, dict[str, float]]
        Le nom de l'émotion prédite et un dictionnaire
        ``{émotion: probabilité}`` pour les six classes.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Le texte doit être une chaîne non vide.")

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "Le texte ne contient aucun mot exploitable après nettoyage "
            "(URL, mention, ponctuation ou chiffres uniquement)."
        )

    if model is None or tokenizer is None or max_len is None:
        loaded_model, loaded_tokenizer, loaded_max_len = load_prediction_artifacts()
        if model is None:
            model = loaded_model
        if tokenizer is None:
            tokenizer = loaded_tokenizer
        if max_len is None:
            max_len = loaded_max_len

    sequence = tokenizer.texts_to_sequences([cleaned])
    if not sequence or len(sequence[0]) == 0:
        raise ValueError("Aucun mot du texte n'est présent dans le vocabulaire.")

    padded = pad_sequences(
        sequence,
        maxlen=max_len,
        padding="post",
        truncating="post",
    )
    probabilities = np.asarray(model.predict(padded, verbose=0)).reshape(-1)

    if probabilities.size != NUM_CLASSES:
        raise ValueError(
            f"Le modèle a renvoyé {probabilities.size} probabilités au lieu de "
            f"{NUM_CLASSES}."
        )

    predicted_index = int(np.argmax(probabilities))
    predicted_emotion = EMOTION_MAPPING[predicted_index]
    probability_dict = {
        EMOTION_MAPPING[index]: float(probabilities[index])
        for index in range(NUM_CLASSES)
    }
    return predicted_emotion, probability_dict


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement EmotionText AI")
    parser.add_argument(
        "--raw-data",
        type=str,
        default=str(DEFAULT_RAW_PATH),
        help="Chemin du dataset Parquet brut.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(DEFAULT_MODELS_DIR),
        help="Dossier de sauvegarde des modèles.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--max-len",
        type=int,
        default=MAX_LEN,
        help="Longueur maximale des séquences (défaut : 42).",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Ne pas entraîner la baseline TF-IDF.",
    )
    parser.add_argument(
        "--skip-rnn",
        action="store_true",
        help="Ne pas entraîner les modèles récurrents.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Chargement et nettoyage des données...")
    df, stats = load_and_clean_data(
        args.raw_data,
        processed_path=DEFAULT_PROCESSED_PATH,
    )
    print("Lignes brutes :", stats["raw_rows"])
    print("Lignes retirées :", stats["raw_rows"] - stats["final_rows"])
    print("Lignes conservées :", stats["final_rows"])
    print("Détail :", json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nRépartition des émotions :")
    print(df["emotion"].value_counts(normalize=True).mul(100).round(2))

    print("\n[2/6] Préparation des séquences...")
    prepared = prepare_datasets(df, max_len=args.max_len)
    print(f"max_len = {prepared['max_len']}")
    print(f"X_train = {prepared['X_train'].shape}")
    print(f"X_val   = {prepared['X_val'].shape}")
    print(f"X_test  = {prepared['X_test'].shape}")

    artifact_paths = save_preprocessing_artifacts(
        prepared["tokenizer"],
        prepared["max_len"],
        models_dir,
        num_words=prepared["num_words"],
    )
    print("Tokenizer sauvegardé :", artifact_paths["tokenizer"])
    print("Configuration sauvegardée :", artifact_paths["config"])

    save_prepared_arrays(
        prepared,
        ROOT / "Data" / "Processed" / "prepared_data.npz",
    )

    results: dict[str, Any] = {}

    if not args.skip_baseline:
        print("\n[3/6] Baseline TF-IDF + régression logistique...")
        baseline = train_baseline(
            prepared["splits"]["train"]["text"],
            prepared["y_train"],
            prepared["splits"]["val"]["text"],
            prepared["y_val"],
            prepared["splits"]["test"]["text"],
            prepared["y_test"],
            models_dir,
            DEFAULT_CONFUSION_DIR,
        )
        results["baseline"] = {
            "val": baseline["val"],
            "test": baseline["test"],
        }
    else:
        print("\n[3/6] Baseline ignorée (--skip-baseline).")

    if not args.skip_rnn:
        print("\n[4/6] Entraînement du SimpleRNN...")
        simple_rnn = train_recurrent_model(
            "simplernn",
            prepared,
            models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        results["simplernn"] = {
            "val": simple_rnn["val"],
            "test": simple_rnn["test"],
            "elapsed_seconds": simple_rnn["elapsed_seconds"],
        }

        print("\n[5/6] Entraînement du LSTM...")
        lstm = train_recurrent_model(
            "lstm",
            prepared,
            models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        results["lstm"] = {
            "val": lstm["val"],
            "test": lstm["test"],
            "elapsed_seconds": lstm["elapsed_seconds"],
        }
    else:
        print("\n[4/6] et [5/6] Modèles récurrents ignorés (--skip-rnn).")

    print("\n[6/6] Résumé des performances")
    rows = []
    for name, values in results.items():
        rows.append(
            {
                "modèle": name,
                "val_accuracy": values["val"]["accuracy"],
                "val_f1_macro": values["val"]["f1_macro"],
                "test_accuracy": values["test"]["accuracy"],
                "test_f1_macro": values["test"]["f1_macro"],
            }
        )
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nMétriques sauvegardées : {metrics_path}")

    # Petit contrôle de bon fonctionnement de predict_text.
    print("\nExemple de prédiction :")
    try:
        emotion, probabilities = predict_text(
            "I am so happy and grateful today!",
        )
        print("Émotion prédite :", emotion)
        print(
            "Probabilités :",
            {name: round(value, 4) for name, value in probabilities.items()},
        )
    except Exception as exc:  # pragma: no cover - diagnostic uniquement
        print("Impossible de tester predict_text :", exc)


if __name__ == "__main__":
    main()
