"""Group-aware probability calibration wrapper (importable so joblib can unpickle it)."""
import numpy as np
from sklearn.base import clone


class GroupCal:
    """Wraps a classifier; fits a softmax temperature on out-of-fold (group-held-out) probabilities."""

    def __init__(self, base, n_classes):
        self.base = base
        self.classes_ = np.arange(n_classes)
        self.models = []
        self.T = 1.0

    def fit_temperature(self, X, y, folds):
        oof = np.zeros((len(y), len(self.classes_)))
        for a, b in folds:
            oof[b] = clone(self.base).fit(X[a], y[a]).predict_proba(X[b])
        eps, best_t, best_ll = 1e-6, 1.0, 1e9
        for T in np.linspace(0.5, 4, 36):
            p = np.clip(oof, eps, 1) ** (1 / T)
            p /= p.sum(1, keepdims=True)
            ll = -np.log(p[np.arange(len(y)), y] + eps).mean()
            if ll < best_ll:
                best_ll, best_t = ll, T
        self.T = float(best_t)
        return self

    def fit_final(self, X, y):
        self.models = [clone(self.base).fit(X, y)]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X) for m in self.models], 0)
        p = np.clip(p, 1e-6, 1) ** (1 / self.T)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
