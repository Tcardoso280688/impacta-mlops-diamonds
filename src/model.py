from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class ModelConfig:
    """Configurações do modelo e do pipeline."""
    n_estimators: int = 200
    max_depth: Optional[int] = None
    random_state: int = 42
    n_jobs: int = -1


def _infer_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Infere colunas numéricas e categóricas a partir do DataFrame.
    """
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    return numeric_cols, categorical_cols


def build_pipeline(
    X: pd.DataFrame,
    config: ModelConfig = ModelConfig(),
) -> Pipeline:
    """
    Constrói um pipeline com:
    - OneHotEncoder para categóricas
    - passthrough para numéricas
    - RandomForestRegressor como estimador final
    """
    numeric_cols, categorical_cols = _infer_feature_types(X)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
    return pipeline