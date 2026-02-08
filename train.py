from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from src.data import train_test_split_diamonds
from src.evaluate import evaluate_regression
from src.model import ModelConfig, build_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Treina modelo de preço de diamantes com MLflow.")
    parser.add_argument("--n_estimators", type=int, default=200, help="Número de árvores (RandomForest).")
    parser.add_argument("--max_depth", type=int, default=None, help="Profundidade máxima das árvores.")
    parser.add_argument("--random_state", type=int, default=42, help="Seed de reprodutibilidade.")
    parser.add_argument("--experiment_name", type=str, default="diamonds-price", help="Nome do experimento MLflow.")
    parser.add_argument("--model_dir", type=str, default="models", help="Diretório para salvar o modelo.")
    parser.add_argument("--model_name", type=str, default="diamond_price_model", help="Nome base do modelo salvo.")
    return parser.parse_args()


def main():
    args = parse_args()

    mlflow.set_experiment(args.experiment_name)

    X_train, X_test, y_train, y_test = train_test_split_diamonds()

    config = ModelConfig(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )

    pipeline = build_pipeline(X_train, config=config)

    with mlflow.start_run():
        # Log de parâmetros
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("random_state", args.random_state)

        # Treino
        pipeline.fit(X_train, y_train)

        # Avaliação
        preds = pipeline.predict(X_test)
        metrics = evaluate_regression(y_test, preds)

        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        # Salvar modelo localmente (artefato)
        model_dir = Path(args.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / f"{args.model_name}.joblib"
        joblib.dump(pipeline, model_path)

        mlflow.log_artifact(str(model_path))

        # Log do modelo no MLflow (sklearn flavor)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=args.model_name,
        )

        print("Treino finalizado")
        print("Métricas:", metrics)
        print("Modelo salvo em:", model_path)


if __name__ == "__main__":
    main()