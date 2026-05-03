import numpy as np


class LogisticRegressionScratch:
    """
    Binary Logistic Regression implemented from scratch using NumPy.
    """

    def __init__(self, lr=0.01, n_iters=1000, lambda_reg=0.0):
        self.lr = lr
        self.n_iters = n_iters
        self.lambda_reg = lambda_reg
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        """Compute sigmoid activation."""
        return 1 / (1 + np.exp(-z))

    def compute_loss(self, y, y_pred):
        """
        Binary cross-entropy loss with L2 regularization.
        """
        n = len(y)
        epsilon = 1e-15  # numerical stability

        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        log_loss = - (1 / n) * np.sum(
            y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred)
        )

        l2_penalty = (self.lambda_reg / (2 * n)) * np.sum(self.weights ** 2)

        return log_loss + l2_penalty

    def fit(self, X, y):
        """
        Train model using gradient descent.
        """
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):

            # Linear model
            linear_model = np.dot(X, self.weights) + self.bias

            # Prediction
            y_pred = self.sigmoid(linear_model)

            # Gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y)) \
                 + (self.lambda_reg / n_samples) * self.weights

            db = (1 / n_samples) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        """Return probability estimates."""
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        """Return binary predictions."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


# =========================================================
# OPTIONAL TEST / COMPARISON BLOCK
# =========================================================
if __name__ == "__main__":

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    import pandas as pd

    # Load dataset (adjust path if needed)
    df = pd.read_csv("data/telecom_churn.csv")

    features = [
        "tenure", "monthly_charges", "total_charges",
        "num_support_calls", "senior_citizen",
        "has_partner", "has_dependents"
    ]

    df = df[features + ["churned"]].dropna()

    X = df[features].values
    y = df["churned"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scaling (important for gradient descent)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # =========================
    # SCRATCH MODEL
    # =========================
    scratch = LogisticRegressionScratch(
        lr=0.1,
        n_iters=2000,
        lambda_reg=0.1
    )

    scratch.fit(X_train, y_train)
    y_pred_scratch = scratch.predict(X_test)

    print("\n--- Scratch Model ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_scratch))
    print("F1:", f1_score(y_test, y_pred_scratch))

    # =========================
    # SKLEARN MODEL (COMPARISON)
    # =========================
    sk_model = LogisticRegression(
        C=1/0.1,
        solver="lbfgs",
        max_iter=2000
    )

    sk_model.fit(X_train, y_train)
    y_pred_sk = sk_model.predict(X_test)

    print("\n--- Sklearn Model ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_sk))
    print("F1:", f1_score(y_test, y_pred_sk))

    # =========================
    # COEFFICIENT COMPARISON
    # =========================
    print("\n--- Coefficient Comparison ---")
    print("Scratch weights:", scratch.weights)
    print("Sklearn weights:", sk_model.coef_[0])