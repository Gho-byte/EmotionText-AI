from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Permet d'exécuter ``streamlit run src/app.py`` depuis la racine.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import EMOTION_MAPPING, clean_text
from src.train import load_prediction_artifacts, predict_text

MODEL_PATH = ROOT / "Models" / "LSTM.keras"
TOKENIZER_PATH = ROOT / "Models" / "tokenizer.pkl"
CONFIG_PATH = ROOT / "Models" / "preprocessing_config.json"

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

EXAMPLES = {
    "Tristesse": "I feel so lonely and empty tonight, nothing makes sense anymore.",
    "Joie": "I am so happy and grateful today, everything is going great!",
    "Amour": "I love you more than words can say, you are my whole world.",
    "Colère": "I am furious, this is completely unacceptable and unfair!",
    "Peur": "I am terrified about what might happen tomorrow, I cannot sleep.",
    "Surprise": "Wow, I did not expect that at all, what an amazing surprise!",
}


@st.cache_resource(show_spinner=False)
def get_artifacts():
    """Charge le modèle et le Tokenizer une seule fois par session."""

    return load_prediction_artifacts(
        model_path=MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        config_path=CONFIG_PATH,
    )


def main() -> None:
    st.set_page_config(
        page_title="EmotionText AI",
        page_icon="💬",
        layout="centered",
    )

    st.title("💬 EmotionText AI")
    st.caption(
        "Classification de textes courts en 6 émotions : "
        "tristesse, joie, amour, colère, peur et surprise."
    )

    st.warning(
        "⚠️ Projet pédagogique : ce modèle n'est pas fiable pour un usage réel "
        "ou une décision automatisée. Les prédictions servent uniquement à "
        "illustrer une démarche de deep learning."
    )

    # Vérification des artefacts avant de construire l'interface.
    missing = [
        str(path)
        for path in (MODEL_PATH, TOKENIZER_PATH)
        if not path.exists()
    ]
    if missing:
        st.error(
            "Artefacts manquants :\n\n"
            + "\n".join(f"- `{path}`" for path in missing)
            + "\n\nLance d'abord `python src/train.py` pour entraîner et "
            "sauvegarder le modèle et le Tokenizer."
        )
        st.stop()

    try:
        model, tokenizer, max_len = get_artifacts()
    except Exception as exc:
        st.error(f"Impossible de charger le modèle : {exc}")
        st.stop()

    # Sidebar : informations sur le modèle.
    with st.sidebar:
        st.header("ℹ️ Modèle")
        st.write("**Architecture :** LSTM")
        st.write(f"**Séquence max :** {max_len} tokens")
        st.write("**Classes :** 6 émotions")
        st.write("**Artefacts :**")
        st.code(
            f"Modèle   : {MODEL_PATH.name}\n"
            f"Tokenizer: {TOKENIZER_PATH.name}",
            language="text",
        )
        st.divider()
        st.write("**Émotions reconnues**")
        for name in EMOTION_MAPPING.values():
            st.write(f"{EMOTION_EMOJIS[name]} {name.capitalize()}")

    # Exemples rapides.
    st.subheader("1. Choisir un exemple (optionnel)")
    example_cols = st.columns(3)
    for index, (label, text) in enumerate(EXAMPLES.items()):
        with example_cols[index % 3]:
            if st.button(label, use_container_width=True):
                st.session_state["text_input"] = text
                st.rerun()

    if "text_input" not in st.session_state:
        st.session_state["text_input"] = ""

    st.subheader("2. Écrire un message")
    text = st.text_area(
        "Texte à analyser",
        key="text_input",
        height=140,
        placeholder="Ex. : I am so happy to see you again!",
        label_visibility="collapsed",
    )

    predict_clicked = st.button(
        "🔎 Prédire l'émotion",
        type="primary",
        use_container_width=True,
    )

    if predict_clicked:
        if not text.strip():
            st.info("Écris un message ou choisis un exemple avant de prédire.")
            return

        with st.spinner("Analyse du message..."):
            try:
                emotion, probabilities = predict_text(
                    text,
                    model=model,
                    tokenizer=tokenizer,
                    max_len=max_len,
                )
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Erreur pendant la prédiction : {exc}")
                return

        emoji = EMOTION_EMOJIS[emotion]
        confidence = probabilities[emotion] * 100

        st.subheader("3. Résultat")
        st.success(f"{emoji} Émotion prédite : **{emotion.upper()}**")

        metric_cols = st.columns(3)
        metric_cols[0].metric("Confiance", f"{confidence:.1f} %")
        metric_cols[1].metric("Classe", emotion.capitalize())
        metric_cols[2].metric("Tokens max", max_len)

        probability_df = pd.DataFrame(
            {
                "Émotion": [name.capitalize() for name in probabilities],
                "Probabilité": list(probabilities.values()),
            }
        ).set_index("Émotion")

        st.write("**Distribution des probabilités**")
        st.bar_chart(probability_df, height=320)

        with st.expander("Voir les probabilités détaillées"):
            display_df = probability_df.copy()
            display_df["Probabilité"] = display_df["Probabilité"].map(
                lambda value: f"{value * 100:.2f} %"
            )
            st.dataframe(display_df, use_container_width=True)

        cleaned = clean_text(text)
        with st.expander("Texte après nettoyage"):
            st.code(cleaned or "(aucun mot exploitable)", language="text")

    st.divider()
    st.caption(
        "EmotionText AI — modèle pédagogique entraîné sur le dataset "
        "dair-ai/emotion. Ne pas utiliser pour du diagnostic ou une décision "
        "sensible."
    )


if __name__ == "__main__":
    main()
