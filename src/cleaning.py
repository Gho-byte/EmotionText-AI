from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# Correspondance officielle du dataset dair-ai/emotion.
EMOTION_MAPPING: dict[int, str] = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
EMOTION_TO_ID: dict[str, int] = {name: idx for idx, name in EMOTION_MAPPING.items()}

# Expressions régulières utilisées par clean_text().
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """Nettoie un message court et renvoie une chaîne prête pour le Tokenizer.

    Parameters
    ----------
    text:
        Valeur brute. Les valeurs non textuelles (NaN, None, nombres, etc.)
        sont converties en chaîne vide.

    Returns
    -------
    str
        Texte en minuscules, sans URL, mention, ponctuation, chiffre ni espace
        superflu.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_PATTERN.sub(" ", text)       # https://..., http://..., www...
    text = MENTION_PATTERN.sub(" ", text)   # @username
    text = NON_ALPHA_PATTERN.sub(" ", text)  # ponctuation + chiffres
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


@dataclass
class CleaningStats:
    """Compte les lignes retirées à chaque étape du nettoyage."""

    raw_rows: int
    missing_or_empty: int = 0
    invalid_labels: int = 0
    empty_after_cleaning: int = 0
    exact_duplicates: int = 0
    conflicting_labels: int = 0
    duplicate_texts: int = 0
    final_rows: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "raw_rows": self.raw_rows,
            "missing_or_empty": self.missing_or_empty,
            "invalid_labels": self.invalid_labels,
            "empty_after_cleaning": self.empty_after_cleaning,
            "exact_duplicates": self.exact_duplicates,
            "conflicting_labels": self.conflicting_labels,
            "duplicate_texts": self.duplicate_texts,
            "final_rows": self.final_rows,
        }


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nettoie un DataFrame ``text`` / ``label`` et supprime les doublons.

    La fonction :

    - vérifie la présence des colonnes ;
    - supprime les lignes sans texte ou avec un label hors de ``0..5`` ;
    - nettoie chaque texte avec :func:`clean_text` ;
    - supprime les doublons exacts ``(text, label)`` ;
    - supprime tous les textes associés à plusieurs labels (ambiguïté) ;
    - conserve une seule occurrence des textes restants ;
    - ajoute une colonne ``emotion`` lisible.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, int]]
        Le DataFrame nettoyé et le détail des lignes retirées.
    """

    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing_columns = {"text", "label"} - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Le DataFrame doit contenir les colonnes "
            f"{sorted(missing_columns)} ; colonnes trouvées : {list(df.columns)}"
        )

    stats = CleaningStats(raw_rows=len(df))

    # 1) Valeurs manquantes / textes vides.
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip().ne("")]
    stats.missing_or_empty = before - len(df)

    # 2) Labels numériques valides et dans l'intervalle 0..5.
    before = len(df)
    labels = pd.to_numeric(df["label"], errors="coerce")
    valid = labels.between(0, 5)
    df = df.loc[valid].copy()
    df["label"] = labels.loc[valid].astype("uint8")
    stats.invalid_labels = before - len(df)

    # 3) Nettoyage du texte (ordre imposé par le brief).
    df["text"] = df["text"].map(clean_text)
    before = len(df)
    df = df[df["text"].str.len() > 0]
    stats.empty_after_cleaning = before - len(df)

    # 4) Doublons exacts (même texte + même label).
    before = len(df)
    df = df.drop_duplicates(subset=["text", "label"], keep="first")
    stats.exact_duplicates = before - len(df)

    # 5) Un même texte associé à deux labels différents : on retire tout.
    labels_per_text = df.groupby("text", sort=False)["label"].nunique()
    ambiguous_texts = labels_per_text[labels_per_text > 1].index
    before = len(df)
    df = df[~df["text"].isin(ambiguous_texts)]
    stats.conflicting_labels = before - len(df)

    # 6) Doublons de texte restants (même label) : on garde la première ligne.
    before = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first")
    stats.duplicate_texts = before - len(df)

    df["emotion"] = df["label"].map(EMOTION_MAPPING)
    df = df.reset_index(drop=True)
    stats.final_rows = len(df)

    return df, stats.as_dict()


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Charge le fichier Parquet brut du projet."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"Format non supporté : {path.suffix} (attendu : .parquet)")
    return pd.read_parquet(path)


def load_and_clean_data(
    raw_path: str | Path,
    processed_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Charge, nettoie et sauvegarde éventuellement le dataset.

    Si ``processed_path`` est fourni, le DataFrame nettoyé est écrit en Parquet
    (le dossier parent est créé automatiquement).
    """

    df = load_raw_data(raw_path)
    cleaned, stats = clean_dataframe(df)

    if processed_path is not None:
        processed_path = Path(processed_path)
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(processed_path, index=False)

    return cleaned, stats
