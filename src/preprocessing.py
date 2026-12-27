import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

COLS_PLAFOND = ["AveRooms", "AveBedrms", "AveOccup", "Population"]


class PretraitementMLP(BaseEstimator, TransformerMixin):
    """Plafonne (p1-p99 du train), applique log1p sur Population, puis standardise."""

    def __init__(self, bas=0.01, haut=0.99):
        self.bas = bas
        self.haut = haut

    def fit(self, X, y=None):
        self.bornes_ = {c: (X[c].quantile(self.bas), X[c].quantile(self.haut))
                        for c in COLS_PLAFOND}
        self.scaler_ = StandardScaler().fit(self._preparer(X))
        self.colonnes_ = list(X.columns)
        return self

    def _preparer(self, X):
        X = X.copy()
        for c, (b, h) in self.bornes_.items():
            X[c] = X[c].clip(b, h)
        X["Population"] = np.log1p(X["Population"])
        return X

    def transform(self, X):
        Z = self.scaler_.transform(self._preparer(X[self.colonnes_]))
        return pd.DataFrame(Z, columns=self.colonnes_, index=X.index)
