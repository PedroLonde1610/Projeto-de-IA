
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    classification_report, confusion_matrix
)

BASE = Path(__file__).resolve().parent
DADOS = BASE / "dados" / "denuncias_v4.csv"
MODELO_SEMANTICO = BASE / "modelos" / "minilm_multilingual"
CLASSES = ["alta", "media", "baixa"]


def criar_vetorizador(modo):
    # Reduz o peso de palavras isoladas.
    # Bigrama/trigrama: "buraco pequeno", "pessoa ficou ferida".
    componentes = [
        ("expressoes", TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(2, 3),
            sublinear_tf=True
        )),
        ("caracteres", TfidfVectorizer(
            analyzer="char_wb",
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(3, 5),
            sublinear_tf=True
        ))
    ]

    pesos = (
        {"expressoes": 0.35, "caracteres": 0.15}
        if modo == "semantico"
        else {"expressoes": 1.0, "caracteres": 0.25}
    )

    return FeatureUnion(
        componentes,
        transformer_weights=pesos
    )


def carregar_encoder():
    if not MODELO_SEMANTICO.is_dir():
        raise FileNotFoundError(
            f"Modelo semantico ausente: {MODELO_SEMANTICO}\n"
            "Transfira o MiniLM para essa pasta."
        )

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(MODELO_SEMANTICO),
        device="cpu",
        local_files_only=True
    )


def gerar_embeddings(encoder, textos):
    if encoder is None:
        return None

    vetores = encoder.encode(
        list(textos),
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return csr_matrix(
        np.asarray(vetores, dtype=np.float32)
    )


def combinar(vetorizado, embeddings):
    if embeddings is None:
        return vetorizado

    return hstack(
        [vetorizado, embeddings],
        format="csr"
    )


def criar_classificador():
    return LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced"
    )


def treinar(modo):
    if not DADOS.exists():
        raise FileNotFoundError(
            f"Dataset nao encontrado: {DADOS}"
        )

    df = pd.read_csv(DADOS).dropna(
        subset=["texto", "prioridade", "assunto"]
    )

    df = df.drop_duplicates(subset=["texto"]).copy()

    textos = df["texto"].astype(str).tolist()
    rotulos = df["prioridade"].astype(str).to_numpy()
    grupos = df["assunto"].astype(str).to_numpy()

    if not set(rotulos).issubset(set(CLASSES)):
        raise ValueError("Foram encontrados rotulos inesperados.")

    encoder = (
        carregar_encoder() if modo == "semantico"
        else None
    )

    # O encoder e pre-treinado e permanece congelado.
    # Nao aprende nada a partir dos rotulos deste dataset.
    embeddings = gerar_embeddings(encoder, textos)

    cv = GroupKFold(n_splits=5)
    previsoes = np.empty(len(df), dtype=object)

    for treino_idx, teste_idx in cv.split(
        textos, rotulos, grupos
    ):
        treino_textos = [textos[i] for i in treino_idx]
        teste_textos = [textos[i] for i in teste_idx]

        vetor = criar_vetorizador(modo)

        X_treino = vetor.fit_transform(treino_textos)
        X_teste = vetor.transform(teste_textos)

        if embeddings is not None:
            X_treino = combinar(
                X_treino, embeddings[treino_idx]
            )
            X_teste = combinar(
                X_teste, embeddings[teste_idx]
            )

        clf = criar_classificador()
        clf.fit(X_treino, rotulos[treino_idx])

        previsoes[teste_idx] = clf.predict(X_teste)

    acuracia = accuracy_score(rotulos, previsoes)
    macro_f1 = f1_score(
        rotulos, previsoes, average="macro"
    )
    recall_alta = recall_score(
        rotulos == "alta",
        previsoes == "alta"
    )

    print("\n=== URBIA V7 ===")
    print("Modo:", modo)
    print("Exemplos:", len(df))
    print(f"Acuracia: {acuracia:.2%}")
    print(f"Macro F1: {macro_f1:.2%}")
    print(f"Recall ALTA: {recall_alta:.2%}")

    print("\nRelatorio:")
    print(classification_report(
        rotulos, previsoes,
        labels=CLASSES,
        zero_division=0
    ))

    matriz = confusion_matrix(
        rotulos, previsoes,
        labels=CLASSES
    )

    print("Matriz de confusao:")
    print(matriz)

    # Modelo final ajustado ao dataset completo.
    vetor_final = criar_vetorizador(modo)
    X = vetor_final.fit_transform(textos)
    X = combinar(X, embeddings)

    clf_final = criar_classificador()
    clf_final.fit(X, rotulos)

    (BASE / "modelos").mkdir(exist_ok=True)
    (BASE / "resultados").mkdir(exist_ok=True)

    joblib.dump({
        "modo": modo,
        "vetorizador": vetor_final,
        "classificador": clf_final
    }, BASE / f"modelos/urbia_v7_{modo}.joblib")

    metricas = {
        "modo": modo,
        "quantidade": int(len(df)),
        "acuracia": float(acuracia),
        "macro_f1": float(macro_f1),
        "recall_alta": float(recall_alta),
        "matriz_confusao": matriz.tolist(),
        "classes": CLASSES,
        "avaliacao": "GroupKFold por assunto em dados sinteticos"
    }

    with open(
        BASE / f"resultados/v7_{modo}.json",
        "w", encoding="utf-8"
    ) as arquivo:
        json.dump(
            metricas, arquivo, indent=2,
            ensure_ascii=False
        )

    print("\nModelo e metricas salvos.")


def prever(texto, modo):
    pacote = joblib.load(
        BASE / f"modelos/urbia_v7_{modo}.joblib"
    )

    vetor = pacote["vetorizador"]
    clf = pacote["classificador"]

    X = vetor.transform([texto])

    if modo == "semantico":
        encoder = carregar_encoder()
        emb = gerar_embeddings(encoder, [texto])
        X = combinar(X, emb)

    probabilidades = clf.predict_proba(X)[0]
    indice = int(np.argmax(probabilidades))

    return {
        "denuncia": texto,
        "prioridade": str(clf.classes_[indice]),
        "pontuacoes": {
            str(c): round(float(p), 4)
            for c, p in zip(
                clf.classes_, probabilidades
            )
        },
        "modelo": modo
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modo",
        choices=["lexico", "semantico"],
        default="lexico"
    )

    parser.add_argument(
        "--texto",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.texto is None:
        treinar(args.modo)
    else:
        print(json.dumps(
            prever(args.texto, args.modo),
            indent=2,
            ensure_ascii=False
        ))
