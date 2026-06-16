"""Load and split the Iris dataset for training."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_data(test_size: float = 0.2, random_state: int = 42):
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
