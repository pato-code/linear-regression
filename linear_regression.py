import numpy as np
from pathlib import Path
from typing import Self

class LinearRegression:

    MSE = 'mse'
    MAE = 'mae'

    def __init__(self):
        self.A: np.ndarray | None = None
        self.b: float = 0.0
        self._cost_function_map = {
            self.MSE: self._mse_cost,
            self.MAE: self._mae_cost,
        }
        self._gradient_function_map = {
            self.MSE: self._mse_gradient,
            self.MAE: self._mae_gradient,
        }

    def _initialize_parameters(self, n_features: int) -> None:
        self.A = np.zeros(n_features)
        self.b = 0.0

    def _validate_input(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if y.ndim not in (1, 2):
            raise ValueError("y must be a 1D or 2D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Number of samples in X and y must be the same.")

    def _mse_cost(self, error: np.ndarray) -> float:
        return float((error ** 2).mean())

    def _mae_cost(self, error: np.ndarray) -> float:
        return float(np.abs(error).mean())

    def _compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost: str = MSE,
    ) -> float:
        y_pred = self.predict(X)
        error = y_pred - y
        cost_fn = self._cost_function_map.get(cost)
        if cost_fn is None:
            raise ValueError(f"Unknown cost function '{cost}'")
        return cost_fn(error)

    def _mse_gradient(self, X: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, float]:
        n_samples = X.shape[0]
        dA = (2 / n_samples) * (X.T @ error)
        db = (2 / n_samples) * np.sum(error)
        return dA, db

    def _mae_gradient(self, X: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, float]:
        n_samples = X.shape[0]
        sign = np.sign(error)
        dA = (1 / n_samples) * (X.T @ sign)
        db = (1 / n_samples) * np.sum(sign)
        return dA, db

    def _compute_gradient(
        self,
        X: np.ndarray,
        error: np.ndarray,
        cost: str = MSE,
    ) -> tuple[np.ndarray, float]:
        gradient_fn = self._gradient_function_map.get(cost)
        if gradient_fn is None:
            raise ValueError(f"Unknown cost function '{cost}'")
        return gradient_fn(X, error)

    def _gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        tolerance: float = 1e-6,
        cost: str = MSE,
    ) -> None:
        n_samples = X.shape[0]
        previous_cost = self._compute_cost(X, y, cost)
        for iteration in range(1, n_iterations + 1):
            y_pred = self.predict(X)
            error = y_pred - y
            dA, db = self._compute_gradient(X, error, cost)
            self.A -= learning_rate * dA
            self.b -= learning_rate * db
            if iteration % 10000 == 0 or iteration == 1:
                current_cost = self._compute_cost(X, y, cost)
                print(f"Iteration {iteration}: cost = {current_cost}")
                if abs(previous_cost - current_cost) < tolerance:
                    print(f"Early stopping at iteration {iteration}: cost change {abs(previous_cost - current_cost)} < {tolerance}")
                    break
                previous_cost = current_cost

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        tolerance: float = 1e-6,
        cost: str = MSE,
    ) -> Self:
        self._validate_input(X, y)
        n_features = X.shape[1]
        if self.A is None or self.A.shape[0] != n_features:
            self._initialize_parameters(n_features)
        self._gradient_descent(X, y, learning_rate, n_iterations, tolerance, cost)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.A is None:
            raise ValueError("Model parameters are not initialized. Call fit() first.")
        return X @ self.A + self.b

    def cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost: str = MSE,
    ) -> float:
        self._validate_input(X, y)
        return self._compute_cost(X, y, cost)

    def least_squares(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.cost(X, y, self.MSE)


def load_boston_data(file_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    file_path = Path(file_path)
    raw_data = np.genfromtxt(file_path, delimiter=',', skip_header=1, usecols=range(1, 15))
    if raw_data.ndim != 2:
        raise ValueError("Unexpected data shape in Boston.csv")
    X = raw_data[:, :-1]
    y = raw_data[:, -1]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def main() -> None:
    X, y = load_boston_data(Path('Boston.csv'))
    model = LinearRegression()
    model.fit(X, y, learning_rate=0.0001, n_iterations=1000000, tolerance=1e-7, cost=LinearRegression.MSE)
    print("Training completed on Boston dataset.")
    print("Final mean squared error:", model.least_squares(X, y))
    print("Coefficients:", model.A)
    print("Bias:", model.b)


if __name__ == '__main__':
    main()
