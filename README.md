# 💎 Projeto MLOps – Previsão de Preço de Diamantes

Este repositório faz parte da disciplina **MLOps – Running ML in Production Environments**.

O objetivo do projeto é demonstrar, passo a passo, a evolução de um fluxo manual em notebooks para um projeto de Machine Learning **organizado, reprodutível, rastreável e pronto para operação**, seguindo boas práticas de MLOps.

---

## 🎯 Problema

Dado um conjunto de características de um diamante (ex.: `carat`, `cut`, `color`, `clarity`, dimensões), o projeto treina um modelo de regressão capaz de **prever o preço** (`price`).

Dataset utilizado: **`diamonds` (Seaborn)**.

---

## 🧱 Estrutura do Projeto

impacta-mlops-diamonds/
│
├── notebooks/
│   └── eda_diamonds.ipynb
│
├── src/
│   ├── data.py          # carregamento e split padronizados
│   ├── model.py         # pipeline de pré-processamento + modelo
│   ├── evaluate.py      # métricas de regressão
│   └── init.py
│
├── app/
│   └── app.py           # aplicação Streamlit para inferência
│
├── tests/
│   ├── test_data.py     # testes do módulo de dados
│   ├── test_model.py    # testes do pipeline
│   ├── test_train.py    # teste de execução do treino
│   └── init.py
│
├── models/
│   └── diamond_price_model.joblib
│
├── train.py             # treino via CLI + MLflow tracking
├── requirements.txt
├── pytest.ini
└── README.md


---

## 🧠 Arquitetura e Conceito (Treino vs Inferência)

Este projeto separa explicitamente:

### ✅ Treino (offline)
- Executado via `train.py`
- Gera o modelo como artefato versionado
- Registra parâmetros, métricas e modelo no **MLflow**

### ✅ Inferência (online)
- Aplicação em **Streamlit**
- **Não treina**, apenas carrega o modelo salvo (`.joblib`)
- Faz previsões em tempo real via formulário

---

## ⚙️ Setup do Ambiente

Recomendado usar ambiente virtual:

### 1) Criar e ativar o ambiente
**Windows (CMD):**
```bash
python -m venv .venv
.venv\Scripts\activate