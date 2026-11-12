import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import joblib
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import recall_score, confusion_matrix

df = pd.read_csv("dados/avaliacao_final_urbia.csv", sep=";")
textos = df["texto"].astype(str).tolist()
real = df["prioridade_esperada"]
classes = ["alta", "media", "baixa"]

encoder = SentenceTransformer(
    "modelos/minilm_multilingual", local_files_only=True
)
emb = encoder.encode(textos, batch_size=16, normalize_embeddings=True)
metricas = []

for versao in ["v7", "v8", "v9"]:
    caminho = f"modelos/urbia_{versao}_semantico.joblib"
    modelo = joblib.load(caminho)

    lex = modelo["vetorizador"].transform(textos)
    X = hstack([lex, csr_matrix(emb)]).tocsr()
    clf = modelo["classificador"]

    pred = clf.predict(X)
    df[f"previsao_{versao}"] = pred

    probs = clf.predict_proba(X)
    for i, classe in enumerate(clf.classes_):
        df[f"{versao}_prob_{classe}"] = probs[:, i]

    metricas.append({
        "modelo": versao.upper(),
        "acuracia": accuracy_score(real, pred),
        "macro_f1": f1_score(real, pred, average="macro"),
        "recall_alta": recall_score(
            real, pred, labels=["alta"], average="macro"
        ),
        "erros": int((real != pred).sum())
    })
Path("resultados").mkdir(exist_ok=True)

resultado = pd.DataFrame(metricas)
print("\n=== COMPARACAO FINAL URBIA ===")
print(resultado.round(4).to_string(index=False))

for versao in ["v7", "v8", "v9"]:
    print(f"\nMATRIZ {versao.upper()}")
    print(confusion_matrix(
        real, df[f"previsao_{versao}"], labels=classes
    ))

df.to_csv(
    "resultados/comparacao_final_urbia.csv",
    index=False, encoding="utf-8-sig"
)
resultado.to_csv(
    "resultados/metricas_finais_urbia.csv",
    index=False, encoding="utf-8-sig"
)

print("\nResultados salvos com sucesso!")
