# Classificação da qualidade de vinhos com Machine Learning

Tech Challenge, Fase 2 (POSTECH DTAT).

Prever, a partir de medidas físico-químicas, se um vinho é de **alta qualidade** (nota 7 ou mais)
ou de **baixa/média qualidade** (nota abaixo de 7).

- **Análise completa:** [notebooks/classificacao_vinhos.ipynb](notebooks/classificacao_vinhos.ipynb)
- **Vídeo executivo:** _a incluir_

## Base de dados

[Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset): 1.143 linhas,
11 variáveis físico-químicas e a nota. Após remover 125 linhas repetidas restam **1.018 vinhos**,
dos quais **137 (13,5%)** são de alta qualidade.

## Metodologia

1. Análise exploratória: distribuições, correlações, outliers e balanceamento.
2. Pré-processamento dentro de um pipeline (imputação, novas features, padronização), ajustado só no treino.
3. Regressão Logística, Random Forest, SVM e Gradient Boosting, com pesos de classe.
4. Escolha por validação cruzada 5x5 no treino, usando a precisão média.
5. Ponto de corte definido no treino; teste (25%) usado só na avaliação final.

## Resultados no teste

| Modelo | Precisão | Revocação | F1 | Precisão média | ROC AUC |
|---|---|---|---|---|---|
| **Random Forest** (escolhido) | 0,53 | 0,71 | 0,61 | 0,68 | 0,92 |
| Gradient Boosting | 0,49 | 0,79 | 0,61 | 0,65 | 0,92 |
| SVM (RBF) | 0,59 | 0,47 | 0,52 | 0,61 | 0,90 |
| Regressão Logística | 0,44 | 0,62 | 0,51 | 0,50 | 0,89 |

Na validação cruzada, Random Forest, SVM e Regressão Logística empatam dentro da margem de variação.
As features criadas quase não alteram o resultado.

**Variáveis mais influentes:** teor alcoólico, sulfatos, acidez volátil e SO2 total.

**Limitações:** base pequena, um só tipo de vinho, sem dados de safra ou processo, e apenas 34 vinhos
de alta qualidade no teste. As relações encontradas são associações, não causas.

## Estrutura

```
data/           base utilizada
notebooks/      análise e modelagem
src/            preparação dos dados e modelos
results/        gráficos e métricas
```

## Como reproduzir

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/classificacao_vinhos.ipynb
```
