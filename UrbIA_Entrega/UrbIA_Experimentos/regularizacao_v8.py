import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

df = pd.read_csv("dados/base_v8_consolidada.csv")

encoder = SentenceTransformer(
    "modelos/minilm_multilingual",
    local_files_only=True
)

emb = encoder.encode(
    df["texto"].tolist(),
    batch_size=16,
    normalize_embeddings=True
)
def criar_vetorizador():
    return FeatureUnion([
        ("palavras", TfidfVectorizer(
            strip_accents="unicode",
            ngram_range=(2, 3)
        )),
        ("caracteres", TfidfVectorizer(
            strip_accents="unicode",
            analyzer="char_wb",
            ngram_range=(3, 5)
        ))
    ], transformer_weights={
        "palavras": 0.35,
        "caracteres": 0.15
    })

y = df["prioridade"].to_numpy()
grupos = df["assunto"].to_numpy()

folds = GroupKFold(n_splits=5).split(df, y, grupos)

particoes = []

for treino, teste in folds:
    vetor = criar_vetorizador()
    A = vetor.fit_transform(df.iloc[treino]["texto"])
    B = vetor.transform(df.iloc[teste]["texto"])

    Xtreino = hstack([A, csr_matrix(emb[treino])]).tocsr()
    Xteste = hstack([B, csr_matrix(emb[teste])]).tocsr()

    particoes.append((treino, teste, Xtreino, Xteste))
resultados = []

for C in [0.01, 0.1, 1, 10, 100]:
    previsoes = np.empty(len(df), dtype=object)

    for treino, teste, Xtreino, Xteste in particoes:
        clf = LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )

        clf.fit(Xtreino, y[treino])
        previsoes[teste] = clf.predict(Xteste)

    resultados.append({
        "C": C,
        "acuracia": accuracy_score(y, previsoes),
        "macro_f1": f1_score(y, previsoes, average="macro"),
        "recall_alta": recall_score(
            y, previsoes, labels=["alta"], average="macro"
        ),
        "alta_como_media": int(
            ((y == "alta") & (previsoes == "media")).sum()
        ),
        "media_como_alta": int(
            ((y == "media") & (previsoes == "alta")).sum()
        )
    })

res = pd.DataFrame(resultados)
print("\n=== REGULARIZACAO V8 ===")
print(res.round(4).to_string(index=False))

res.to_csv(
    "resultados/regularizacao_v8.csv",
    index=False
)
resultados = []

for C in [0.01, 0.1, 1, 10, 100]:
    previsoes = np.empty(len(df), dtype=object)

    for treino, teste, Xtreino, Xteste in particoes:
        clf = LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )

        clf.fit(Xtreino, y[treino])
        previsoes[teste] = clf.predict(Xteste)

    resultados.append({
        "C": C,
        "acuracia": accuracy_score(y, previsoes),
        "macro_f1": f1_score(y, previsoes, average="macro"),
        "recall_alta": recall_score(
            y, previsoes, labels=["alta"], average="macro"
        ),
        "alta_como_media": int(
            ((y == "alta") & (previsoes == "media")).sum()
        ),
        "media_como_alta": int(
            ((y == "media") & (previsoes == "alta")).sum()
        )
    })

res = pd.DataFrame(resultados)
print("\n=== REGULARIZACAO V8 ===")
print(res.round(4).to_string(index=False))

res.to_csv(
    "resultados/regularizacao_v8.csv",
    index=False
)
