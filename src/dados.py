"""Carga, limpeza e criação de features da base de vinhos."""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "WineQT.csv"
CORTE_ALTA_QUALIDADE = 7
ALVO = "alta_qualidade"

NOMES_PT = {
    "fixed acidity": "Acidez fixa",
    "volatile acidity": "Acidez volátil",
    "citric acid": "Ácido cítrico",
    "residual sugar": "Açúcar residual",
    "chlorides": "Cloretos",
    "free sulfur dioxide": "SO2 livre",
    "total sulfur dioxide": "SO2 total",
    "density": "Densidade",
    "pH": "pH",
    "sulphates": "Sulfatos",
    "alcohol": "Teor alcoólico",
    "quality": "Nota de qualidade",
}


def carregar_bruto() -> pd.DataFrame:
    return pd.read_csv(CAMINHO_DADOS)


def limpar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Remove o Id e as linhas repetidas, e cria a variável alvo binária.

    As repetidas saem antes da divisão treino/teste para que o mesmo vinho
    não apareça nos dois lados.
    """
    df = bruto.drop(columns="Id").drop_duplicates().reset_index(drop=True)
    df[ALVO] = (df["quality"] >= CORTE_ALTA_QUALIDADE).astype(int)
    return df


def criar_features(X: pd.DataFrame) -> pd.DataFrame:
    """Combinações com sentido enológico. Usa só a própria linha (sem vazamento)."""
    X = X.copy()
    X["so2_ligado"] = X["total sulfur dioxide"] - X["free sulfur dioxide"]
    X["proporcao_so2_livre"] = X["free sulfur dioxide"] / X["total sulfur dioxide"]
    X["razao_volatil_fixa"] = X["volatile acidity"] / X["fixed acidity"]
    X["alcool_por_densidade"] = X["alcohol"] / X["density"]
    return X


def separar_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # "quality" sai das entradas: o alvo é derivado dela.
    return df.drop(columns=["quality", ALVO]), df[ALVO]
