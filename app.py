from pathlib import Path

import pandas as pd
import streamlit as st

from src.baseline import predict_prompt_with_confidence, train_baseline
from src.models import load_jsonl

DATA_PATH = (
    Path("data/robac_full.jsonl")
    if Path("data/robac_full.jsonl").exists()
    else Path("data/sample.jsonl")
)


@st.cache_data
def load_df(path: str) -> pd.DataFrame:
    df = pd.DataFrame([it.model_dump() for it in load_jsonl(Path(path))])
    return df.sort_values(["an", "materie", "id"], ascending=[False, True, True]).reset_index(
        drop=True
    )


@st.cache_resource
def load_clf(path: str):
    return train_baseline(Path(path), run_cv=False)


st.set_page_config(page_title="RoBac-Dataset", layout="wide")
st.title("RoBac-Dataset")

df = load_df(str(DATA_PATH))

# 1. Filtre în cascadă (Materie -> Profil -> An -> Căutare literală, fără crash pe C++/f(x))
c1, c2, c3, c4 = st.columns([2, 1.5, 1, 2])
materie = c1.selectbox("Materie", ["Toate"] + sorted(df["materie"].unique()))
sub = df if materie == "Toate" else df[df["materie"] == materie]

profil = c2.selectbox("Profil", ["Toate"] + sorted(sub["profil"].unique()))
if profil != "Toate":
    sub = sub[sub["profil"] == profil]

an = c3.selectbox("An", ["Toți"] + sorted(sub["an"].unique().tolist(), reverse=True))
if an != "Toți":
    sub = sub[sub["an"] == an]

query = c4.text_input("Căutare", placeholder="ex: C++, f(x), matrice, Caragiale")
if query.strip():
    q = query.strip()
    mask = sub["cerinta_text"].str.contains(q, case=False, na=False, regex=False) | sub[
        "barem_text"
    ].str.contains(q, case=False, na=False, regex=False)
    sub = sub[mask]

view = sub.reset_index(drop=True)
n_bar = int(view["barem_text"].notna().sum())
st.write(f"**{len(view)}** / {len(df)} itemi ({n_bar} cu barem oficial)")

# 2. Tabel interactiv (click pe un rând pentru a-l inspecta)
cols = [
    "an",
    "sesiune",
    "materie",
    "profil",
    "sectiune",
    "numar_cerinta",
    "puncte",
    "cerinta_text",
]
event = st.dataframe(
    view[cols],
    width="stretch",
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    height=300,
    column_config={
        "an": st.column_config.NumberColumn("An", format="%d"),
        "puncte": st.column_config.NumberColumn("Puncte", format="%.1f"),
        "cerinta_text": st.column_config.TextColumn("Enunț", width="large"),
    },
)

# 3. Vizualizare item selectat (read-only, lizibil pe proiector)
if len(view) > 0:
    rows_sel = event.selection.rows
    sel = rows_sel[0] if rows_sel and rows_sel[0] < len(view) else 0
    row = view.iloc[sel]

    st.caption(
        f"`{row['id']}` · {row['materie']} · {int(row['an'])} ({row['sesiune']}) · "
        f"{row['profil']} · {row['sectiune']} · {row['puncte']:g}p · {row['topic_curricular']}"
    )

    if pd.notna(row["context_suport"]) and str(row["context_suport"]).strip():
        with st.expander("Context suport", expanded=False):
            st.text(str(row["context_suport"]))

    left, right = st.columns(2)
    with left:
        st.markdown("**Enunț**")
        with st.container(border=True):
            st.text(str(row["cerinta_text"]))
    with right:
        st.markdown("**Barem oficial**")
        with st.container(border=True):
            if pd.notna(row["barem_text"]):
                st.text(str(row["barem_text"]))
            else:
                st.text("null (fără barem oficial disponibil)")

    with st.expander("JSON brut (schema BacItem)", expanded=False):
        st.json({k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()})

# 4. Test live clasificator baseline
prompt = st.text_input(
    "Test clasificator (TF-IDF + MultinomialNB)",
    placeholder="ex: fie functia f(x) definita pe R  |  Scrieti un program C++  |  sall boss",
)
if prompt.strip():
    clf = load_clf(str(DATA_PATH))
    if clf is not None:
        label, conf = predict_prompt_with_confidence(clf, prompt)
        if label.startswith("Incert") and conf > 0:
            probs = clf.predict_proba([prompt])[0]
            closest = str(clf.classes_[int(probs.argmax())])
            st.write(f"Predicție: **{label}** · cel mai apropiat: **{closest}** ({conf * 100:.0f}%)")
        else:
            st.write(f"Predicție: **{label}** ({conf * 100:.0f}%)")
