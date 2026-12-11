import numpy as np

from linear_regression import MyOwnLinearRegression


def test_linear_regression_on_random_data():
    # 生成 y = 3x + 2，再加少量随机噪声
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    y = 3.0 * X.flatten() + 2.0 + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(
        learning_rate=0.01,
        n_iters=2000,
    )
    model.fit(X, y)

    # 学到的权重应接近 3，偏置应接近 2
    assert abs(model.weights[0] - 3.0) < 0.3
    assert abs(model.bias - 2.0) < 0.3


def test_predict_returns_correct_shape():
    model = MyOwnLinearRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])

    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions.shape == y.shape
