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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

df = pd.read_csv("dados/base_v8_consolidada.csv")

encoder = SentenceTransformer(
    "modelos/minilm_multilingual",
    local_files_only=True
)

embeddings = encoder.encode(
    df["texto"].tolist(),
    batch_size=16,
    normalize_embeddings=True
)

def criar_tfidf():
    return FeatureUnion([
        ("palavras", TfidfVectorizer(
            strip_accents="unicode", ngram_range=(2, 3))),
        ("caracteres", TfidfVectorizer(
            strip_accents="unicode",
            analyzer="char_wb", ngram_range=(3, 5)))
    ], transformer_weights={
        "palavras": 0.35,
        "caracteres": 0.15
    })
folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

y = df["prioridade"].to_numpy()
resultados = []

for modo in ["tfidf", "minilm", "combinado"]:
    previsoes = np.empty(len(df), dtype=object)

    for treino, teste in folds.split(df, y):
        if modo == "minilm":
            Xtreino = embeddings[treino]
            Xteste = embeddings[teste]
        else:
            vetor = criar_tfidf()
            A = vetor.fit_transform(df.iloc[treino]["texto"])
            B = vetor.transform(df.iloc[teste]["texto"])

            if modo == "tfidf":
                Xtreino, Xteste = A, B
            else:
                Xtreino = hstack([
                    A, csr_matrix(embeddings[treino])
                ]).tocsr()
                Xteste = hstack([
                    B, csr_matrix(embeddings[teste])
                ]).tocsr()

        clf = LogisticRegression(
            C=1,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
        clf.fit(Xtreino, y[treino])
        previsoes[teste] = clf.predict(Xteste)

    resultados.append({
        "modelo": modo,
        "acuracia": accuracy_score(y, previsoes),
        "macro_f1": f1_score(y, previsoes, average="macro"),
        "recall_alta": recall_score(
            y, previsoes, labels=["alta"], average="macro"
        )
    })

resultado = pd.DataFrame(resultados)
print("\n=== ABLACAO URBIA V8 ===")
print(resultado.to_string(index=False))

resultado.to_csv(
    "resultados/ablacao_v8.csv", index=False
)
