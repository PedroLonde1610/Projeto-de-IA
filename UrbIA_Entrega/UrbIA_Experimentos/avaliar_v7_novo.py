import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import joblib
from pathlib import Path
from sentence_transformers import SentenceTransformer
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import recall_score, confusion_matrix, classification_report

base = Path("dados")
df = pd.read_csv(base / "teste_generalizacao_urbia.csv", sep=";", encoding="utf-8-sig")
modelo = joblib.load("modelos/urbia_v7_semantico.joblib")
encoder = SentenceTransformer("modelos/minilm_multilingual", local_files_only=True)
textos = df["texto"].astype(str).tolist()

X_lex = modelo["vetorizador"].transform(textos)
X_sem = encoder.encode(textos, batch_size=16, normalize_embeddings=True)
X = hstack([X_lex, csr_matrix(X_sem)]).tocsr()
clf = modelo["classificador"]
df["previsao"] = clf.predict(X)
prob = clf.predict_proba(X)

for i, classe in enumerate(clf.classes_):
    df["prob_" + classe] = prob[:, i]

real = df["prioridade_esperada"]
pred = df["previsao"]
classes = ["alta", "media", "baixa"]

print("\n=== GENERALIZACAO URBIA V7 ===")
print(f"Acuracia: {accuracy_score(real, pred):.2%}")
print(f"Macro F1: {f1_score(real, pred, average='macro'):.2%}")
print(f"Recall ALTA: {recall_score(real, pred, labels=['alta'], average='macro'):.2%}")
print("\nMatriz de confusao [alta, media, baixa]:")
print(confusion_matrix(real, pred, labels=classes))
print("\nRelatorio:\n", classification_report(real, pred, labels=classes, zero_division=0))

df["correto"] = real == pred
Path("resultados").mkdir(exist_ok=True)
df.to_csv("resultados/generalizacao_v7_completa.csv", index=False, encoding="utf-8-sig")
erros = df[~df["correto"]]
erros.to_csv("resultados/erros_generalizacao_v7.csv", index=False, encoding="utf-8-sig")
print("\nErros:", len(erros))
print(erros[["id", "texto", "prioridade_esperada", "previsao"]].to_string(index=False))
