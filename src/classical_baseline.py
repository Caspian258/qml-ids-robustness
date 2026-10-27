"""Baseline clásico: división por semilla, modelos y variantes de columnas (ablación de TTL)."""

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import fit_category_levels, encode, VAL_SIZE

TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]      # las tres columnas del atajo (bitácora §8)
VARIANTS = ["completo", "sin_ttl", "solo_ttl"]   # variantes de columnas de la tabla de resultados


def make_split(train_clean, seed, verbose=False):
    """Divide train_clean con `seed` (20% a validación, estratificado por familia), aprende los
    niveles categóricos solo con su parte de train y devuelve
    (X_tr, y_tr, X_val, y_val, fam_val, levels)."""
    tr, va = train_test_split(train_clean, test_size=VAL_SIZE,
                              stratify=train_clean["attack_cat"], random_state=seed)
    levels = fit_category_levels(tr)                     # reglas aprendidas SOLO con la parte de train
    X_tr, X_va = encode(tr, levels), encode(va, levels)  # misma codificación para ambas partes
    if verbose:
        print(f"seed {seed}: X_tr {X_tr.shape}, X_val {X_va.shape}, "
              f"niveles {[len(v) for v in levels.values()]}")
    return (X_tr, tr["label"].to_numpy(), X_va, va["label"].to_numpy(),
            va["attack_cat"].to_numpy(), levels)


def build_models(seed):
    """Crea la regresión logística y el random forest con la configuración de 01_baseline_clasico.ipynb."""
    return {
        "logreg": Pipeline([("escala", StandardScaler()),
                            ("modelo", LogisticRegression(max_iter=1000, random_state=seed))]),
        "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
    }


def models_for_variant(variant, seed):
    """Devuelve los modelos de una variante: árbol de profundidad 3 para solo TTL; logística y RF para las demás."""
    if variant == "solo_ttl":
        return {"arbol_ttl": DecisionTreeClassifier(max_depth=3, random_state=seed)}
    return build_models(seed)


def select_columns(X, variant):
    """Devuelve las columnas que usa cada variante: todas, todas menos TTL, o solo TTL."""
    if variant == "completo":
        return X                              # las 56 columnas
    if variant == "sin_ttl":
        return X.drop(columns=TTL_COLS)       # drop(): quita las columnas de TTL
    if variant == "solo_ttl":
        return X[TTL_COLS]                    # únicamente TTL
    raise ValueError(f"variante desconocida: {variant}")   # evita que un error de dedo pase como "completo"