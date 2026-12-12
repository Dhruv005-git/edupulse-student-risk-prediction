import numpy as np

class LogisticRegressionScratch:
    def __init__(
        self,
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight=None,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.class_weight = class_weight

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def compute_loss(self, y, probabilities, sample_weights):
        eps = 1e-12
        probabilities = np.clip(probabilities, eps, 1 - eps)

        loss = -np.mean(
            sample_weights
            * (
                y * np.log(probabilities)
                + (1 - y) * np.log(1 - probabilities)
            )
        )

        regularization = (self.l2 / 2) * np.sum(self.weights ** 2)

        return loss + regularization

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must contain only 0 and 1.")

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        if self.class_weight == "balanced":
            class_counts = np.bincount(y.astype(int), minlength=2)

            if np.any(class_counts == 0):
                raise ValueError("Training data must contain both classes.")

            class_weights = n_samples / (2.0 * class_counts)
            sample_weights = class_weights[y.astype(int)]
        elif self.class_weight is None:
            sample_weights = np.ones(n_samples)
        else:
            raise ValueError(
                "class_weight must be None or 'balanced'."
            )

        for epoch in range(self.epochs):
            linear_output = X @ self.weights + self.bias
            probabilities = self.sigmoid(linear_output)

            errors = probabilities - y

            weighted_errors = sample_weights * errors

            dw = (X.T @ weighted_errors) / n_samples
            dw += self.l2 * self.weights

            db = np.mean(weighted_errors)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if epoch % 10 == 0 or epoch == self.epochs - 1:
                updated_probabilities = self.sigmoid(
                    X @ self.weights + self.bias
                )
                loss = self.compute_loss(
                    y, updated_probabilities, sample_weights
                )
                self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise ValueError("Train the model before making predictions.")

        X = np.asarray(X, dtype=float)
        return self.sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)