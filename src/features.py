import numpy as np

VILLES = {
    "LA": (34.05, -118.24),
    "SF": (37.77, -122.42),
    "SD": (32.72, -117.16),
    "SJ": (37.34, -121.89),
    "SAC": (38.58, -121.49),
}


def ajouter_geo(X):
    """Ajoute les distances (en degrés) aux grandes villes et la distance minimale."""
    X = X.copy()
    for nom, (lat, lon) in VILLES.items():
        X[f"Dist_{nom}"] = np.sqrt((X["Latitude"] - lat) ** 2 + (X["Longitude"] - lon) ** 2)
    X["DistMinVille"] = X[[f"Dist_{n}" for n in VILLES]].min(axis=1)
    return X
