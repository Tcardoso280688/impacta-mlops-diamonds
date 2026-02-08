from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DiamondsDataConfig:
    """Configurações padrão para preparação do dataset 'diamonds'."""
    target_col: str = "price"
    test_size: float = 0.2
    random_state: int = 42


def load_diamonds() -> pd.DataFrame:
    """
    Carrega o dataset 'diamonds' do seaborn.

    Returns
    -------
    pd.DataFrame
        DataFrame com os dados completos.
    """
    return sns.load_dataset("diamonds")


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "price",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separa features (X) e target (y).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset completo.
    target_col : str
        Nome da coluna alvo.

    Returns
    -------
    X : pd.DataFrame
        Features (todas as colunas exceto target).
    y : pd.Series
        Target (coluna de preço).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target '{target_col}' não encontrada no DataFrame.")

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def train_test_split_diamonds(
    config: DiamondsDataConfig = DiamondsDataConfig(),
):
    """
    Carrega o dataset 'diamonds' e retorna (X_train, X_test, y_train, y_test),
    garantindo split reprodutível.
    """
    df = load_diamonds()
    X, y = split_features_target(df, target_col=config.target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    return X_train, X_test, y_train, y_test
