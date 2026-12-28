"""Definição, comparação e avaliação dos modelos."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from dados import criar_features

SEMENTE = 42


def montar_pipeline(modelo, com_features: bool = True) -> Pipeline:
    """Todo o pré-processamento fica no pipeline, ajustado só nos dados de treino."""
    passos = []
    if com_features:
        passos.append(("features", FunctionTransformer(criar_features)))
    passos += [
        ("faltantes", SimpleImputer(strategy="median")),
        ("padronizacao", StandardScaler()),
        ("modelo", modelo),
    ]
    return Pipeline(passos)


def modelos() -> dict:
    return {
        "Referência (chute pela proporção)": DummyClassifier(strategy="prior"),
        "Regressão Logística": LogisticRegression(class_weight="balanced", max_iter=5000),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, class_weight="balanced",
            random_state=SEMENTE, n_jobs=-1),
        "SVM (RBF)": SVC(class_weight="balanced", C=1.0),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_depth=3, max_iter=200,
            class_weight="balanced", random_state=SEMENTE),
    }


def comparar(X, y, com_features: bool = True) -> pd.DataFrame:
    """Validação cruzada estratificada 5x5, só com os dados de treino."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMENTE)
    linhas = []
    for nome, modelo in modelos().items():
        r = cross_validate(montar_pipeline(modelo, com_features), X, y, cv=cv,
                           scoring=["average_precision", "roc_auc"])
        linhas.append({
            "modelo": nome,
            "precisao_media": r["test_average_precision"].mean(),
            "desvio": r["test_average_precision"].std(),
            "roc_auc": r["test_roc_auc"].mean(),
        })
    return pd.DataFrame(linhas).set_index("modelo")


def pontuacoes(pipeline, X) -> np.ndarray:
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def limiar_por_f1(pipeline, X, y) -> float:
    """Escolhe o ponto de corte com previsões fora da dobra, sem tocar no teste."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    metodo = "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"
    s = cross_val_predict(pipeline, X, y, cv=cv, method=metodo)
    if s.ndim == 2:
        s = s[:, 1]
    precisao, revocacao, limiares = precision_recall_curve(y, s)
    f1 = 2 * precisao[:-1] * revocacao[:-1] / np.clip(precisao[:-1] + revocacao[:-1], 1e-12, None)
    return float(limiares[np.argmax(f1)])


def avaliar(y, s, limiar: float) -> dict:
    previsto = (s >= limiar).astype(int)
    return {
        "acuracia": accuracy_score(y, previsto),
        "acuracia_balanceada": balanced_accuracy_score(y, previsto),
        "precisao": precision_score(y, previsto, zero_division=0),
        "revocacao": recall_score(y, previsto),
        "f1": f1_score(y, previsto),
        "precisao_media": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
    }
