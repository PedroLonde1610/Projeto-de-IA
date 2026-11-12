import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer

print("Carregando UrbIA V7 semântico...")

pacote = joblib.load("modelos/urbia_v7_semantico.joblib")
modelo = SentenceTransformer(
    "modelos/minilm_multilingual",
    device="cpu",
    local_files_only=True
)

vetorizador = pacote["vetorizador"]
classificador = pacote["classificador"]

print("\n=== URBIA V7 - TESTE INTERATIVO ===")
print("Digite sua denúncia ou 'sair' para encerrar.\n")

while True:
    try:
        frase = input("Sua denúncia: ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if frase.lower() == "sair":
        break

    if not frase:
        continue

    X_texto = vetorizador.transform([frase])
    embedding = modelo.encode(
        [frase],
        normalize_embeddings=True,
        show_progress_bar=False
    )
    X = hstack([X_texto, csr_matrix(embedding)], format="csr")

    probabilidades = classificador.predict_proba(X)[0]
    indice = int(np.argmax(probabilidades))

    print("\n" + "=" * 45)
    print("PRIORIDADE:", classificador.classes_[indice].upper())
    print("\nPontuações:")

    for classe, prob in zip(classificador.classes_, probabilidades):
        print(f"{classe.upper()}: {prob:.2%}")

    print("=" * 45 + "\n")
