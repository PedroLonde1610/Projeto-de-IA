import os, json, sqlite3
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from datetime import datetime
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
DB = BASE / "denuncias.db"
MIN_CHARS, MAX_CHARS = 10, 1000
CATEGORIAS = ["Buraco na via", "Iluminação pública", "Vazamento de água ou esgoto",
              "Calçada ou passeio danificado", "Árvore ou poda", "Semáforo ou sinalização",
              "Poste ou rede elétrica", "Bueiro ou drenagem", "Lixo ou entulho", "Outro problema"]

app = FastAPI(title="UrbIA")
estado = {}

def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con

@app.on_event("startup")
def iniciar():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS denuncias (
            id INTEGER PRIMARY KEY AUTOINCREMENT, criada_em TEXT, categoria TEXT,
            endereco TEXT, texto TEXT, prioridade TEXT, pontuacoes TEXT,
            resolvida INTEGER NOT NULL DEFAULT 0)""")
        colunas = [c["name"] for c in con.execute("PRAGMA table_info(denuncias)")]
        if "resolvida" not in colunas:  # banco criado antes desta versão
            con.execute("ALTER TABLE denuncias ADD COLUMN resolvida INTEGER NOT NULL DEFAULT 0")
    try:
        estado["modelo"] = joblib.load(BASE / "modelos/urbia_v7_semantico.joblib")
        estado["encoder"] = SentenceTransformer(
            str(BASE / "modelos/minilm_multilingual"), local_files_only=True)
    except Exception as e:
        estado["erro"] = str(e)

def limpar(texto: str, minimo: int, maximo: int, campo: str) -> str:
    texto = " ".join(texto.split())
    if len(texto) < minimo:
        raise HTTPException(422, f"{campo}: escreva pelo menos {minimo} caracteres.")
    if len(texto) > maximo:
        raise HTTPException(422, f"{campo}: use no máximo {maximo} caracteres.")
    return texto

def prever(texto: str):
    if "erro" in estado:
        raise HTTPException(503, "O modelo não está disponível no servidor.")
    try:
        m, enc = estado["modelo"], estado["encoder"]
        X = hstack([m["vetorizador"].transform([texto]),
                    csr_matrix(enc.encode([texto], normalize_embeddings=True))]).tocsr()
        clf = m["classificador"]
        pont = {c: round(float(p), 4) for c, p in zip(clf.classes_, clf.predict_proba(X)[0])}
        return max(pont, key=pont.get), pont
    except Exception:
        raise HTTPException(500, "Erro ao classificar a denúncia.")

class Classificar(BaseModel):
    texto: str

class NovaDenuncia(BaseModel):
    categoria: str
    endereco: str
    texto: str

@app.post("/api/classificar")
def classificar(d: Classificar):
    texto = limpar(d.texto, MIN_CHARS, MAX_CHARS, "Descrição")
    prioridade, pont = prever(texto)
    return {"denuncia": texto, "prioridade": prioridade, "pontuacoes": pont}

@app.get("/api/categorias")
def categorias():
    return CATEGORIAS

@app.post("/api/denuncias")
def criar(d: NovaDenuncia):
    if d.categoria not in CATEGORIAS:
        raise HTTPException(422, "Escolha um tipo de problema da lista.")
    endereco = limpar(d.endereco, 5, 150, "Endereço")
    texto = limpar(d.texto, MIN_CHARS, MAX_CHARS, "Descrição")
    prioridade, pont = prever(texto)
    with db() as con:
        cur = con.execute(
            "INSERT INTO denuncias (criada_em, categoria, endereco, texto, prioridade, pontuacoes) VALUES (?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), d.categoria, endereco, texto,
             prioridade, json.dumps(pont)))
    return {"id": cur.lastrowid, "prioridade": prioridade, "pontuacoes": pont}

@app.get("/api/denuncias")
def listar(prioridade: str | None = None):
    sql, args = "SELECT * FROM denuncias", []
    if prioridade in ("alta", "media", "baixa"):
        sql += " WHERE prioridade = ?"
        args.append(prioridade)
    with db() as con:
        linhas = con.execute(sql + " ORDER BY resolvida, id DESC LIMIT 200", args).fetchall()
    return [{**dict(l), "resolvida": bool(l["resolvida"]), "pontuacoes": json.loads(l["pontuacoes"])} for l in linhas]

class EstadoDenuncia(BaseModel):
    resolvida: bool

@app.patch("/api/denuncias/{id}")
def atualizar(id: int, d: EstadoDenuncia):
    with db() as con:
        cur = con.execute("UPDATE denuncias SET resolvida = ? WHERE id = ?", (int(d.resolvida), id))
    if cur.rowcount == 0:
        raise HTTPException(404, "Denúncia não encontrada. Ela pode já ter sido apagada.")
    return {"id": id, "resolvida": d.resolvida}

@app.delete("/api/denuncias/{id}")
def apagar(id: int):
    with db() as con:
        cur = con.execute("DELETE FROM denuncias WHERE id = ?", (id,))
    if cur.rowcount == 0:
        raise HTTPException(404, "Denúncia não encontrada. Ela pode já ter sido apagada.")
    return {"id": id, "apagada": True}

@app.get("/api/estatisticas")
def estatisticas():
    with db() as con:
        pri = con.execute("SELECT prioridade, COUNT(*) n FROM denuncias GROUP BY prioridade").fetchall()
        cat = con.execute("SELECT categoria, COUNT(*) n FROM denuncias GROUP BY categoria ORDER BY n DESC").fetchall()
    return {"total": sum(r["n"] for r in pri),
            "prioridades": {r["prioridade"]: r["n"] for r in pri},
            "categorias": {r["categoria"]: r["n"] for r in cat}}

@app.get("/api/saude")
def saude():
    return {"ok": "erro" not in estado, "detalhe": estado.get("erro")}

app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="site")
