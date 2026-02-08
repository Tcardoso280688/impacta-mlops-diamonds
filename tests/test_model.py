from src.data import train_test_split_diamonds
from src.model import build_pipeline


def test_build_pipeline_fit_predict():
    X_train, X_test, y_train, y_test = train_test_split_diamonds()
    pipeline = build_pipeline(X_train)

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    assert len(preds) == len(y_test)