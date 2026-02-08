from src.data import load_diamonds, split_features_target, train_test_split_diamonds


def test_load_diamonds_returns_dataframe():
    df = load_diamonds()
    assert df is not None
    assert df.shape[0] > 0
    assert "price" in df.columns


def test_split_features_target():
    df = load_diamonds()
    X, y = split_features_target(df, target_col="price")
    assert "price" not in X.columns
    assert y.name == "price"
    assert len(X) == len(y)


def test_train_test_split_diamonds_shapes():
    X_train, X_test, y_train, y_test = train_test_split_diamonds()
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0