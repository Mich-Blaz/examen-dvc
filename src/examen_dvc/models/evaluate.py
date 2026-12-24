from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("scaler", scaler_deja_entraine),
    ("model", modele_deja_entraine),
])