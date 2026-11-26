# UrbIA — Sistema Inteligente de Classificação e Priorização de Denúncias Urbanas

**Projeto Prático — Inteligência Artificial (SIN 323)**  
**Universidade Federal de Viçosa (UFV)**  
**Versão:** V7 Semântica  
**Linguagem:** Python 3.12  
**Tipo:** Prova de Conceito (*Proof of Concept* — PoC)

---

## 1. Descrição do projeto

O **UrbIA** é um sistema inteligente desenvolvido para auxiliar a classificação e priorização de denúncias relacionadas a problemas de infraestrutura e serviços urbanos.

O projeto utiliza técnicas de **Processamento de Linguagem Natural (NLP)** e **Aprendizado de Máquina** para interpretar descrições escritas em português e classificar automaticamente as ocorrências em três níveis:

| Prioridade | Descrição |
|---|---|
| **Alta** | Situações com perigo imediato, acidentes ou ameaça concreta à segurança |
| **Média** | Problemas existentes que exigem intervenção, sem evidência clara de emergência imediata |
| **Baixa** | Solicitações preventivas, melhorias programáveis ou demandas informativas |

O UrbIA tem como objetivo demonstrar a aplicação de Inteligência Artificial à triagem inicial de denúncias urbanas.

**Importante:** o sistema é um protótipo acadêmico. Suas previsões não substituem avaliações técnicas ou decisões de órgãos públicos.

## 2. Objetivo

Desenvolver uma solução funcional que receba uma denúncia urbana em linguagem natural e utilize Inteligência Artificial para estimar sua prioridade.

### Objetivos específicos

- Interpretar relatos urbanos em português brasileiro.
- Extrair características textuais e semânticas.
- Classificar denúncias em alta, média ou baixa prioridade.
- Apresentar pontuações para cada classe.
- Avaliar o desempenho por meio de métricas de classificação.
- Investigar erros e limitações do modelo.

## 3. Tecnologias utilizadas

| Tecnologia | Finalidade |
|---|---|
| Python 3.12 | Desenvolvimento e execução |
| Sentence Transformers | Representação semântica das denúncias |
| MiniLM multilíngue | Geração de embeddings |
| TF-IDF | Extração de características lexicais |
| Scikit-learn | Treinamento e classificação |
| Regressão Logística | Predição da prioridade |
| PyTorch | Execução do MiniLM |
| Pandas | Manipulação dos datasets |
| NumPy | Operações numéricas |
| SciPy | Combinação de matrizes |
| Joblib | Persistência do classificador |
| FastAPI | Backend e API da interface web |
| Uvicorn | Servidor para executar o backend |
| SQLite | Armazenamento das denúncias registradas |
| HTML, CSS e JavaScript | Interface web |

O modelo de linguagem utilizado é:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

## 4. Arquitetura da solução

A versão V7 combina representações semânticas e características lexicais para classificar as denúncias.

O fluxo de processamento é:

```text
Denúncia em linguagem natural
              |
              v
      Processamento textual
              |
       +------+------+
       |             |
       v             v
     TF-IDF        MiniLM
       |          Embeddings
       |             |
       +------+------+
              |
              v
   Combinação das características
              |
              v
      Regressão Logística
              |
              v
   Prioridade: Alta, Média ou Baixa
              |
              v
   Resultado e pontuações das classes
```

### 4.1. Extração lexical com TF-IDF

O TF-IDF identifica padrões textuais utilizando:

- Sequências de duas e três palavras.
- Sequências de três a cinco caracteres.

Os componentes recebem pesos de 0,35 e 0,15, respectivamente, na combinação lexical.

### 4.2. Representação semântica com MiniLM

O MiniLM transforma cada denúncia em um vetor de **384 dimensões**.

Esses embeddings permitem representar relações semânticas entre relatos escritos de maneiras diferentes.

O modelo MiniLM é utilizado com pesos pré-treinados. Não foi realizado fine-tuning de seus parâmetros.

### 4.3. Classificação

As representações TF-IDF e MiniLM são concatenadas e utilizadas como entrada de um classificador de **Regressão Logística multinomial**, implementado com Scikit-learn.

A classificação final corresponde à classe com maior pontuação prevista pelo classificador.

## 5. Estrutura dos arquivos

A pasta principal deve possuir a seguinte organização:

```text
UrbIA_V7_Final/
│
├── README.md
├── requirements.txt
├── urbia_v7.py
├── testar_semantico.py
├── app.py                 # backend FastAPI
├── static/                # interface web
│   ├── index.html
│   ├── denunciar.html
│   ├── denuncias.html
│   ├── painel.html
│   ├── sobre.html
│   ├── css/style.css
│   └── js/app.js
├── denuncias.db
├── dados/
│   ├── denuncias_v4.csv
│   └── avaliacao_final_urbia.csv
│
└── modelos/
    ├── urbia_v7_semantico.joblib
    │
    └── minilm_multilingual/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        ├── tokenizer_config.json
        ├── 1_Pooling/
        └── outros arquivos do modelo
```

**Observação:** `avaliacao_final_urbia.csv` é necessário para reproduzir a avaliação de 90 denúncias. Ele deve ser incluído na entrega caso essa reprodução seja desejada.

Os demais arquivos do MiniLM devem ser mantidos integralmente, conforme a estrutura original do modelo.

## 6. Requisitos do sistema

Para executar o projeto, recomenda-se:

- Python 3.12.
- Sistema operacional Linux ou Windows.
- Bibliotecas listadas em `requirements.txt`.
- Arquivos locais do MiniLM.
- Modelo V7 previamente treinado.

O projeto foi desenvolvido e testado em ambiente Ubuntu com execução em CPU.

### 6.1. Criar o ambiente virtual no Linux

Abra o terminal dentro da pasta `UrbIA_V7_Final`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

### 6.2. Criar o ambiente virtual no Windows

Abra o PowerShell dentro da pasta do projeto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instale as dependências:

```powershell
python -m pip install -r requirements.txt
```

### 6.3. Verificar a instalação

Execute:

```bash
python -c "import torch, sklearn, pandas, sentence_transformers; print('Dependencias OK')"
```

Se não ocorrerem erros de importação, as principais bibliotecas estão disponíveis.

**Observação:** a instalação das dependências normalmente exige acesso à internet. A execução do modelo pode ser realizada offline após a instalação e a disponibilização dos pesos.

## 7. Como executar o UrbIA V7

A versão V7 oferece classificação direta pelo terminal e testes interativos.

### 7.1. Classificar uma denúncia

Execute:

```bash
python urbia_v7.py --modo semantico --texto "Um poste caiu e há fios energizados expostos na calçada."
```

O sistema retorna um resultado em JSON contendo a denúncia, a prioridade prevista e as pontuações das três classes.

Exemplo ilustrativo do formato:

```json
{
  "denuncia": "Um poste caiu e há fios energizados expostos na calçada.",
  "prioridade": "alta",
  "pontuacoes": {
    "alta": 0.85,
    "baixa": 0.02,
    "media": 0.13
  },
  "modelo": "semantico"
}
```

Os valores acima são apenas ilustrativos. As pontuações reais são calculadas pelo modelo.

### 7.2. Executar o modo interativo

Para testar diferentes denúncias sem iniciar o programa novamente:

```bash
python testar_semantico.py
```

Esse script carrega o classificador e o modelo semântico, permitindo informar novos textos para classificação.

### 7.3. Executar offline

No Linux:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Depois execute:

```bash
python urbia_v7.py --modo semantico --texto "Há um buraco dificultando a passagem dos veículos."
```

No PowerShell:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
```

A execução offline exige que os pesos do MiniLM já estejam disponíveis na pasta `modelos/minilm_multilingual`.

## 8. Dataset utilizado

O treinamento da versão V7 utilizou **557 registros sintéticos**, organizados em três níveis de prioridade e distribuídos entre 15 categorias de problemas urbanos.

Esses registros foram derivados de **134 situações sintéticas originais**, por meio de variações linguísticas e paráfrases.

A base pública de atendimentos urbanos de Curitiba foi consultada para identificar assuntos relevantes, mas não forneceu os relatos livres e as prioridades utilizados no treinamento.

Portanto, os 557 registros não representam 557 denúncias reais independentes.

O principal arquivo de treinamento é:

```text
dados/denuncias_v4.csv
```

As colunas utilizadas pelo pipeline incluem:

- `texto`: descrição da denúncia.
- `assunto`: categoria temática.
- `prioridade`: rótulo de referência.

## 9. Como reproduzir o treinamento da V7

O projeto permite treinar novamente o classificador utilizando o dataset fornecido e os pesos pré-treinados do MiniLM.

### 9.1. Conferir os arquivos

Antes de iniciar, confirme a existência de:

```text
urbia_v7.py
dados/denuncias_v4.csv
modelos/minilm_multilingual/
```

### 9.2. Preservar o modelo original

Antes de reproduzir o treinamento, recomenda-se fazer uma cópia de segurança de:

```text
modelos/urbia_v7_semantico.joblib
```

Isso evita perder o modelo entregue caso o treinamento gere um novo arquivo com o mesmo nome.

### 9.3. Executar o treinamento

Com o ambiente virtual ativado, execute:

```bash
python urbia_v7.py --modo semantico
```

Esse comando executa o fluxo de treinamento e avaliação configurado no script original da V7.

O processo utiliza:

1. Carregamento do dataset.
2. Geração dos embeddings MiniLM.
3. Extração de características TF-IDF.
4. Combinação das representações.
5. Validação cruzada.
6. Treinamento do classificador final.
7. Salvamento do modelo.

O treinamento utiliza uma Regressão Logística com regularização `C=1`, ponderação balanceada das classes e até 2.000 iterações.

### 9.4. Validação cruzada

A V7 utiliza **GroupKFold com cinco divisões**, agrupando os exemplos pelo campo `assunto`.

Isso evita que o mesmo assunto esteja simultaneamente nos conjuntos de treinamento e validação de uma determinada divisão.

A validação por assunto é mais restritiva que uma divisão aleatória por linha, mas não substitui uma avaliação com denúncias reais independentes.

### 9.5. Resultados da validação cruzada

Os resultados registrados no desenvolvimento da V7 foram:

| Métrica | Resultado |
|---|---:|
| Acurácia | 90,66% |
| Macro F1 | 90,31% |
| Recall de alta | 93,22% |

Esses resultados correspondem à validação cruzada no conjunto sintético de desenvolvimento.

Diferenças de bibliotecas, ambiente ou configuração podem afetar a reprodução numérica exata.

## 10. Como reproduzir a avaliação final

Além da validação cruzada, a V7 foi avaliada em um conjunto de **90 denúncias sintéticas adicionais**, com 30 registros de cada prioridade.

O arquivo é:

```text
dados/avaliacao_final_urbia.csv
```

Ele utiliza separador `;` e contém as colunas:

```text
id
texto
assunto
prioridade_esperada
justificativa
evidencia_de_gravidade
```

### 10.1. Verificar o conjunto de avaliação

Execute:

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv(
    "dados/avaliacao_final_urbia.csv",
    sep=";",
    encoding="utf-8-sig"
)

print("Total:", len(df))
print(df["prioridade_esperada"].value_counts())
PY
```

O resultado esperado é de 90 registros, sendo 30 de cada classe.

### 10.2. Executar a avaliação

Para reproduzir a avaliação, utilize o classificador salvo em:

```text
modelos/urbia_v7_semantico.joblib
```

O procedimento consiste em:

1. Carregar o modelo V7 e o MiniLM.
2. Transformar os 90 textos com o TF-IDF previamente ajustado.
3. Gerar os embeddings semânticos.
4. Concatenar as características.
5. Calcular as previsões.
6. Comparar previsões e rótulos esperados.
7. Calcular acurácia, Macro F1, recall de alta e matriz de confusão.

Um script completo para reproduzir essa avaliação aparece na próxima seção.

## 11. Script para reproduzir as métricas finais

Crie um arquivo chamado `avaliar_v7.py` na pasta principal do projeto com o código abaixo:

```python
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import joblib
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv(
    "dados/avaliacao_final_urbia.csv",
    sep=";",
    encoding="utf-8-sig"
)

modelo = joblib.load(
    "modelos/urbia_v7_semantico.joblib"
)

encoder = SentenceTransformer(
    "modelos/minilm_multilingual",
    local_files_only=True
)

textos = df["texto"].astype(str).tolist()

X_lex = modelo["vetorizador"].transform(textos)

X_sem = encoder.encode(
    textos,
    batch_size=16,
    normalize_embeddings=True
)

X = hstack([
    X_lex,
    csr_matrix(X_sem)
]).tocsr()

classificador = modelo["classificador"]

previsoes = classificador.predict(X)

real = df["prioridade_esperada"]

classes = ["alta", "media", "baixa"]

print("=== AVALIACAO URBIA V7 ===")

print(
    f"Acuracia: "
    f"{accuracy_score(real, previsoes):.2%}"
)

print(
    f"Macro F1: "
    f"{f1_score(real, previsoes, average='macro'):.2%}"
)

print(
    f"Recall alta: "
    f"{recall_score(real, previsoes, labels=['alta'], average='macro'):.2%}"
)

print("\nMatriz de confusao:")

print(
    confusion_matrix(
        real,
        previsoes,
        labels=classes
    )
)

print("\nRelatorio completo:")

print(
    classification_report(
        real,
        previsoes,
        labels=classes,
        zero_division=0
    )
)

df["previsao_v7"] = previsoes

os.makedirs("resultados", exist_ok=True)

df.to_csv(
    "resultados/avaliacao_v7.csv",
    index=False,
    encoding="utf-8-sig"
)
```

Execute:

```bash
python avaliar_v7.py
```

O programa calculará as métricas do modelo salvo e produzirá:

```text
resultados/avaliacao_v7.csv
```

## 12. Resultados finais

No conjunto sintético de 90 denúncias, a versão V7 apresentou:

| Métrica | Resultado |
|---|---:|
| **Acurácia** | **91,11%** |
| **Macro F1** | **91,05%** |
| **Recall da classe alta** | **83,33%** |
| Previsões corretas | 82 de 90 |
| Erros | 8 de 90 |

### Matriz de confusão

| Classe real / Prevista | Alta | Média | Baixa |
|---|---:|---:|---:|
| Alta | 25 | 5 | 0 |
| Média | 1 | 27 | 2 |
| Baixa | 0 | 0 | 30 |

A matriz demonstra que o modelo identificou corretamente 25 das 30 denúncias de alta prioridade.

Entretanto, cinco ocorrências graves foram classificadas como prioridade média.

O resultado reforça a necessidade de manter supervisão humana em aplicações de triagem urbana.

## 13. Limitações

A versão V7 apresenta limitações importantes:

- Dependência de dados sintéticos de treinamento.
- Ausência de validação operacional com denúncias reais.
- Possibilidade de classificação incorreta de emergências.
- Dificuldade com relatos ambíguos ou situações pouco representadas.
- Sensibilidade à composição dos dados de treinamento.
- Pontuações que não representam probabilidades de risco calibradas ou garantidas.
- A interface não possui autenticação: qualquer pessoa pode marcar como resolvida ou apagar denúncias.
- As denúncias são guardadas em SQLite local, adequado a demonstração, não a uso em produção.

O sistema não deve ser utilizado como mecanismo autônomo de atendimento emergencial.

## 14. Reprodutibilidade

Para reproduzir a versão V7, é necessário disponibilizar:

- Código-fonte `urbia_v7.py`.
- Código de teste `testar_semantico.py`.
- Script de avaliação `avaliar_v7.py`.
- Dataset `denuncias_v4.csv`.
- Dataset `avaliacao_final_urbia.csv`.
- Pesos completos do MiniLM.
- Arquivo `urbia_v7_semantico.joblib`.
- `requirements.txt`.
- Este `README.md`.

O `requirements.txt` deve registrar as dependências instaladas no ambiente utilizado no desenvolvimento.

Para uma reprodução fiel, recomenda-se utilizar Python 3.12 e versões de bibliotecas compatíveis com as registradas.

A reprodução do treinamento pode gerar pequenas diferenças numéricas em função de versões, bibliotecas e características do ambiente.

## 15. Trabalhos futuros

Como possibilidades de evolução do UrbIA, destacam-se:

- Obter denúncias reais anonimizadas e rotuladas por especialistas.
- Ampliar a diversidade dos cenários de treinamento.
- Melhorar o reconhecimento de ocorrências críticas.
- Avaliar a calibração das pontuações previstas.
- Implementar mecanismos de revisão humana.
- Integrar o classificador a uma interface de atendimento.
- Estudar a generalização em diferentes municípios.
- Integrar o classificador a uma interface de atendimento
- Evoluir a interface com autenticação, mapa e anexo de fotos

## 16. Interface web

A interface permite registrar denúncias e acompanhar sua prioridade, usando o modelo V7 por meio de um backend FastAPI.

### 16.1. Funcionalidades

| Página | Função |
|---|---|
| Início | Apresentação do sistema e acesso rápido |
| Denunciar | Formulário com tipo de problema, endereço e descrição. Exibe a prioridade calculada |
| Denúncias | Lista as denúncias, com filtro por prioridade. Permite marcar como resolvida (ou reabrir) e apagar |
| Painel | Total de denúncias e gráficos por prioridade e por tipo de problema |
| Sobre | Explicação da IA, métricas e limitações |

### 16.2. Como executar

Com o ambiente virtual ativado e as dependências instaladas
(`python -m pip install -r requirements.txt`), na pasta `UrbIA_V7_Final`:

```powershell
python -m uvicorn app:app --reload
```

Acesse `http://127.0.0.1:8000`. A documentação interativa da API fica em `http://127.0.0.1:8000/docs`.

O arquivo `denuncias.db` é criado automaticamente na primeira execução. Para limpar os dados de teste, pare o servidor e apague esse arquivo.

### 16.3. Endpoints da API

| Método | Rota | Descrição |
|---|---|---|
| POST | /api/classificar | Classifica um texto sem salvá-lo |
| GET | /api/categorias | Lista os tipos de problema |
| POST | /api/denuncias | Valida, classifica e salva uma denúncia |
| GET | /api/denuncias | Lista denúncias (filtro opcional `?prioridade=alta`) |
| PATCH | /api/denuncias/{id} | Marca como resolvida ou reabre |
| DELETE | /api/denuncias/{id} | Apaga uma denúncia |
| GET | /api/estatisticas | Contagens para o painel |
| GET | /api/saude | Informa se o modelo foi carregado |

### 16.4. Tratamento de entradas inválidas e erros

| Situação | Resposta |
|---|---|
| Descrição com menos de 10 ou mais de 1000 caracteres | 422 com mensagem na tela |
| Endereço com menos de 5 ou mais de 150 caracteres | 422 com mensagem na tela |
| Tipo de problema fora da lista | 422 |
| Denúncia inexistente (resolver ou apagar) | 404 |
| Modelo não carregado | 503 |
| Falha ao classificar | 500 |
| Servidor desligado | Mensagem de conexão na interface |

Os textos exibidos na página são escapados, o que impede a injeção de HTML por meio das denúncias.

### 16.5. Testes realizados

(Preencha com os resultados reais.)

| Caso | Entrada | Esperado | Resultado |
|---|---|---|---|
| Alta | "Um poste caiu e há fios expostos na calçada." | Alta | |
| Média | "Há um buraco na rua dificultando a passagem." | Média | |
| Baixa | "Gostaria de solicitar a poda preventiva de uma árvore." | Baixa | |
| Vazio | (campo em branco) | Erro de validação | |
| Muito curto | "buraco" | Erro de validação | |
| Muito longo | mais de 1000 caracteres | Erro de validação | |
| Modelo ausente | renomear o `.joblib` | Aviso de modelo indisponível | |

### 16.6. Limitações da interface

- Não há autenticação: qualquer pessoa pode resolver ou apagar denúncias.
- O banco SQLite é local e voltado para demonstração.
- Endereço e tipo de problema são apenas registrados; o modelo classifica somente a descrição.
- As pontuações exibidas não são probabilidades calibradas.

## 17. Conclusão

O UrbIA V7 demonstra a aplicação de Inteligência Artificial à classificação automática de denúncias urbanas utilizando uma arquitetura híbrida de representação textual.

A combinação de TF-IDF, MiniLM multilíngue e Regressão Logística permitiu alcançar **91,11% de acurácia e 91,05% de Macro F1** em um conjunto sintético de avaliação com 90 relatos.

O modelo apresentou capacidade de distinguir diferentes níveis de prioridade, embora ainda apresente limitações no reconhecimento de algumas ocorrências graves.

O projeto constitui uma **prova de conceito funcional**, com metodologia reproduzível, resultados quantitativos e limitações explicitamente documentadas.

---

**UrbIA — Projeto Prático de Inteligência Artificial**  
**Universidade Federal de Viçosa — SIN 323 — 2026/2**
