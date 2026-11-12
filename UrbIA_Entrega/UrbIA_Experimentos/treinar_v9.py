import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

original = pd.read_csv("dados/base_situacoes_originais.csv")
completa = pd.read_csv("dados/base_v8_consolidada.csv")

assert len(original) == 134
assert len(completa) == 224
assert original["texto"].tolist() == completa["texto"].iloc[:134].tolist()

encoder = SentenceTransformer(
    "modelos/minilm_multilingual",
    local_files_only=True
)
emb = encoder.encode(
    completa["texto"].tolist(),
    batch_size=16,
    normalize_embeddings=True
)
def vetorizador():
    return FeatureUnion([
        ("palavras", TfidfVectorizer(
            strip_accents="unicode", ngram_range=(2, 3))),
        ("caracteres", TfidfVectorizer(
            strip_accents="unicode",
            analyzer="char_wb", ngram_range=(3, 5)))
    ], transformer_weights={
        "palavras": 0.35, "caracteres": 0.15
    })

def treinar(treino, teste):
    v = vetorizador()
    x1 = v.fit_transform(completa.iloc[treino]["texto"])
    x2 = v.transform(original.iloc[teste]["texto"])
    X1 = hstack([x1, csr_matrix(emb[treino])]).tocsr()
    X2 = hstack([x2, csr_matrix(emb[teste])]).tocsr()

    clf = LogisticRegression(
        C=10, max_iter=2000,
        class_weight="balanced", random_state=42
    )
    clf.fit(X1, completa.iloc[treino]["prioridade"])
    return clf.predict(X2)

folds = list(GroupKFold(n_splits=5).split(
    original, original["prioridade"], original["assunto"]
))

metricas = {}
for nome, total in [("controle_134", 134), ("expandido_224", 224)]:
    previsoes = np.empty(134, dtype=object)
    for _, teste in folds:
        assuntos = set(original.iloc[teste]["assunto"])
        treino = np.array([
            i for i in range(total)
            if completa.iloc[i]["assunto"] not in assuntos
        ])
        previsoes[teste] = treinar(treino, teste)

    real = original["prioridade"]
    metricas[nome] = {
        "acuracia": accuracy_score(real, previsoes),
        "macro_f1": f1_score(real, previsoes, average="macro"),
        "recall_alta": recall_score(
            real, previsoes, labels=["alta"], average="macro"
        )
    }
print("\n=== COMPARACAO CONTROLADA V8 ===")
for nome, m in metricas.items():
    print("\n", nome)
    for k, valor in m.items():
        print(f"{k}: {valor:.2%}")

Path("resultados").mkdir(exist_ok=True)
Path("modelos").mkdir(exist_ok=True)

with open("resultados/comparacao_v9.json", "w") as f:
    json.dump(metricas, f, indent=2)

v = vetorizador()
Xlex = v.fit_transform(completa["texto"])
X = hstack([Xlex, csr_matrix(emb)]).tocsr()

clf = LogisticRegression(
    C=10, max_iter=2000,
    class_weight="balanced", random_state=42
)
clf.fit(X, completa["prioridade"])

joblib.dump({
    "modo": "semantico",
    "vetorizador": v,
    "classificador": clf
}, "modelos/urbia_v9_semantico.joblib")

print("\nModelo V8 salvo com sucesso.")
print("Arquivo: modelos/urbia_v9_semantico.joblib")
