"""
Análisis Comparativo de Métodos de Aprendizaje Automático
Clasificación Tabular de Exoplanetas (NASA Exoplanet Archive)
Proyecto Integrador - Fase 3
Archivo: evaluacion_modelos_exoplanetas.py
"""

import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import (StratifiedKFold, train_test_split, cross_validate,
                                     GridSearchCV)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
SEED = 42
FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq", "koi_insol",
            "koi_model_snr", "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag", "ra", "dec"]
LEAK = ["koi_score", "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]
TARGET = "koi_disposition"

# Valores por defecto (igual que tu script original). Con --grid se actualizan solos.
PARAMS = {
    "Gaussian Naive Bayes": {},
    "Arbol de Decision": {"random_state": SEED},
    "Random Forest": {"random_state": SEED, "n_jobs": -1},
    "XGBoost": {"random_state": SEED, "eval_metric": "logloss", "n_jobs": -1},
    "LightGBM": {"random_state": SEED, "verbose": -1, "n_jobs": -1},
    "CatBoost": {"random_seed": SEED, "verbose": 0, "thread_count": -1},
    "Hist Gradient Boosting": {"random_state": SEED},
}
# Mallas pequenas para --grid (se buscan SOLO sobre el entrenamiento, 5 pliegues, F1;
# SMOTE/imputacion/escalado van dentro del pipeline en cada pliegue)
GRIDS = {
    "Gaussian Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
    "Arbol de Decision": {"clf__max_depth": [None, 5, 10, 20], "clf__min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 20],
                      "clf__min_samples_leaf": [1, 3]},
    "XGBoost": {"clf__n_estimators": [200, 400], "clf__max_depth": [3, 6],
                "clf__learning_rate": [0.05, 0.1]},
    "LightGBM": {"clf__n_estimators": [200, 400], "clf__num_leaves": [31, 63],
                 "clf__learning_rate": [0.05, 0.1]},
    "CatBoost": {"clf__iterations": [300, 600], "clf__depth": [4, 6],
                 "clf__learning_rate": [0.05, 0.1]},
    "Hist Gradient Boosting": {"clf__max_iter": [200, 400], "clf__learning_rate": [0.05, 0.1],
                               "clf__max_leaf_nodes": [31, 63]},
}
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def make_model(name, weighted=False, pos_ratio=1.0):
    p = dict(PARAMS[name])
    if weighted:  # alternativa a SMOTE: pesos de clase
        if name in ("Arbol de Decision", "Random Forest", "LightGBM", "Hist Gradient Boosting"):
            p["class_weight"] = "balanced"
        elif name == "CatBoost":
            p["auto_class_weights"] = "Balanced"
        elif name == "XGBoost":
            p["scale_pos_weight"] = pos_ratio
    cls = {"Gaussian Naive Bayes": GaussianNB, "Arbol de Decision": DecisionTreeClassifier,
           "Random Forest": RandomForestClassifier, "XGBoost": XGBClassifier,
           "LightGBM": LGBMClassifier, "CatBoost": CatBoostClassifier,
           "Hist Gradient Boosting": HistGradientBoostingClassifier}[name]
    return cls(**p)


def make_pipe(name, sampler="smote", pos_ratio=1.0):
    steps = [("imp", SimpleImputer(strategy="median")), ("esc", RobustScaler())]
    if sampler == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("clf", make_model(name, weighted=(sampler == "pesos"), pos_ratio=pos_ratio)))
    return Pipeline(steps)


def ic95(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def cv_run(name, X, y, cv, sampler="smote"):
    pr = (y == 0).sum() / (y == 1).sum()
    res = cross_validate(make_pipe(name, sampler, pr), X, y, cv=cv, scoring=SCORING,
                         return_train_score=False)
    row = {"Modelo": name, "n_train": len(y)}
    for m in SCORING:
        v = res[f"test_{m}"]
        lo, hi = ic95(v)
        row.update({f"{m}_media": v.mean(), f"{m}_sd": v.std(ddof=1),
                    f"{m}_ic95_inf": lo, f"{m}_ic95_sup": hi})
    row["t_fit_s"] = res["fit_time"].mean()
    return row, res["test_f1"]


def corrected_t(d, n_train, n_test):
    """t remuestreada corregida (Nadeau y Bengio, 2003) sobre diferencias por pliegue."""
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    prev = 0
    for rank, i in enumerate(order):
        prev = max(prev, (m - rank) * pvals[i])
        adj[i] = min(1, prev)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="cumulative_2026.10.19_20.00.40.csv")
    ap.add_argument("--rapido", action="store_true", help="omite ablations e importancias")
    ap.add_argument("--grid", action="store_true",
                    help="Grid Search real sobre el entrenamiento (si no, hiperparametros por defecto)")
    ap.add_argument("--out", default="resultados")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv, comment="#")
    df = df[df[TARGET].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    df["y"] = (df[TARGET] == "CONFIRMED").astype(int)
    print(f"Registros CONFIRMED + FALSE POSITIVE: {len(df)}")
    print(df["y"].value_counts().rename({1: "CONFIRMED", 0: "FALSE POSITIVE"}))

    # 1) Particion ANTES de todo
    tr, te = train_test_split(df, test_size=0.20, stratify=df["y"], random_state=SEED)
    Xtr, ytr, Xte, yte = tr[FEATURES], tr["y"].values, te[FEATURES], te["y"].values
    print(f"Entrenamiento: {len(tr)} | Prueba: {len(te)}")
    pd.DataFrame({"conjunto": ["total", "entrenamiento", "prueba"],
                  "n": [len(df), len(tr), len(te)],
                  "CONFIRMED": [df.y.sum(), ytr.sum(), yte.sum()],
                  "FALSE_POSITIVE": [(df.y == 0).sum(), (ytr == 0).sum(), (yte == 0).sum()]}
                 ).to_csv(f"{a.out}/datos_particion.csv", index=False)

    cv = StratifiedKFold(10, shuffle=True, random_state=SEED)  # mismos pliegues para todos
    names = list(PARAMS)

    # 1b) (Opcional) Grid Search real, solo con el entrenamiento
    if a.grid:
        best_params = {}
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
        for n in names:
            print("Grid Search:", n)
            gs = GridSearchCV(make_pipe(n, "smote"), GRIDS[n], cv=inner, scoring="f1", n_jobs=1)
            gs.fit(Xtr, ytr)
            best = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
            PARAMS[n].update(best)
            best_params[n] = {"mejores": best, "f1_cv_interno": round(gs.best_score_, 4)}
        json.dump(best_params, open(f"{a.out}/mejores_hiperparametros.json", "w"),
                  indent=2, default=str)
    else:
        print("Hiperparametros: valores por defecto de cada libreria (sin Grid Search).")

    # 2) CV 10 pliegues (SMOTE dentro de cada pliegue)
    rows, f1s = [], {}
    for n in names:
        print("CV:", n)
        r, f = cv_run(n, Xtr, ytr, cv)
        rows.append(r); f1s[n] = f
    cvtab = pd.DataFrame(rows)
    cvtab.to_csv(f"{a.out}/tabla1_cv.csv", index=False)

    # 3) Prueba independiente + tiempos
    test_rows, fitted = [], {}
    for n in names:
        pipe = make_pipe(n, "smote")
        t0 = time.perf_counter(); pipe.fit(Xtr, ytr); tfit = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = pipe.predict(Xte); tpred = time.perf_counter() - t0
        proba = pipe.predict_proba(Xte)[:, 1]
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        test_rows.append({"Modelo": n, "accuracy": accuracy_score(yte, pred),
                          "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
                          "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, proba),
                          "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                          "t_entrenamiento_s": tfit, "t_inferencia_ms_por_1000":
                          tpred / len(Xte) * 1000 * 1000})
        fitted[n] = pipe
    tt = pd.DataFrame(test_rows); tt.to_csv(f"{a.out}/tabla2_prueba.csv", index=False)

    # 4) Pruebas estadisticas (t corregida + Holm), sobre F1 por pliegue
    best = cvtab.sort_values("f1_media", ascending=False)["Modelo"].iloc[0]
    n_tr_fold = int(len(ytr) * 0.9); n_te_fold = len(ytr) - n_tr_fold
    pairs = [(b, base) for b in ["XGBoost", "LightGBM", "CatBoost", "Hist Gradient Boosting", "Random Forest"]
             for base in ["Gaussian Naive Bayes", "Arbol de Decision"]]
    pairs += [(b, "Random Forest") for b in ["XGBoost", "CatBoost"]]
    pairs += [("XGBoost", "CatBoost")]
    out = []
    for a_, b_ in pairs:
        d = f1s[a_] - f1s[b_]
        t, p = corrected_t(d, n_tr_fold, n_te_fold)
        out.append({"A": a_, "B": b_, "dif_F1_media": d.mean(), "t_corregida": t, "p": p})
    st = pd.DataFrame(out); st["p_Holm"] = holm(st["p"].values)
    st.to_csv(f"{a.out}/tabla3_pruebas.csv", index=False)
    print("Mejor modelo en CV (F1):", best)

    if not a.rapido:
        # 5) Importancia por permutacion (prueba) para el top 3
        top3 = list(cvtab.sort_values("f1_media", ascending=False)["Modelo"].iloc[:3])
        fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
        order = None
        for i, (ax, n) in enumerate(zip(axs, top3)):
            pi = permutation_importance(fitted[n], Xte, yte, scoring="f1", n_repeats=10,
                                        random_state=SEED, n_jobs=1)
            s = pd.Series(pi.importances_mean, index=FEATURES)
            s.to_frame("importancia").to_csv(f"{a.out}/importancia_{n.replace(' ', '_')}.csv")
            if order is None:
                order = s.sort_values(ascending=False).index
            s = s.reindex(order)
            ax.barh(s.index, s.values, xerr=pi.importances_std[[FEATURES.index(f) for f in order]])
            ax.set_title(f"{n} ({i + 1}.º lugar)"); ax.invert_yaxis()
            ax.set_xlabel("Disminución del F1 al permutar")
        axs[0].set_ylabel("Característica astrofísica")
        plt.tight_layout(); plt.savefig(f"{a.out}/figura1_importancia.png", dpi=300)

        # 6) Ablation A: con vs sin variables con fuga (SMOTE dentro del pliegue)
        abl = []
        for n in ["Gaussian Naive Bayes", "Random Forest", "XGBoost", "Hist Gradient Boosting"]:
            for etiqueta, cols in [("sin fuga (13 variables)", FEATURES),
                                   ("con fuga (+ koi_score y koi_fpflag_*)", FEATURES + LEAK)]:
                r, _ = cv_run(n, tr[cols], ytr, cv)
                abl.append({"Modelo": n, "Conjunto": etiqueta, "f1_media": r["f1_media"],
                            "f1_sd": r["f1_sd"], "roc_auc_media": r["roc_auc_media"],
                            "recall_media": r["recall_media"]})
        pd.DataFrame(abl).to_csv(f"{a.out}/ablation_A_fuga.csv", index=False)

        # 7) Ablation B: tratamiento del desbalance
        abl = []
        for n in ["Random Forest", "XGBoost", "LightGBM"]:
            for samp in ["smote", "pesos", "ninguno"]:
                r, _ = cv_run(n, Xtr, ytr, cv, sampler=samp)
                abl.append({"Modelo": n, "Desbalance": samp, "f1_media": r["f1_media"],
                            "f1_sd": r["f1_sd"], "recall_media": r["recall_media"],
                            "precision_media": r["precision_media"]})
        pd.DataFrame(abl).to_csv(f"{a.out}/ablation_B_desbalance.csv", index=False)

    # Tablas listas para el articulo (mismo estilo que tu Tabla 1 original)
    t1 = pd.DataFrame({
        "Condición o modelo": cvtab["Modelo"],
        "n": cvtab["n_train"],
        "F1-Score": cvtab["f1_media"].map("{:.3f}".format),
        "σ F1": cvtab["f1_sd"].map("±{:.3f}".format),
        "IC 95% F1": [f"[{l:.3f}, {u:.3f}]" for l, u in zip(cvtab["f1_ic95_inf"], cvtab["f1_ic95_sup"])],
        "ROC-AUC": cvtab["roc_auc_media"].map("{:.3f}".format),
        "σ AUC": cvtab["roc_auc_sd"].map("±{:.3f}".format),
        "Precisión": cvtab["precision_media"].map("{:.3f}".format),
        "Recall": cvtab["recall_media"].map("{:.3f}".format),
        "Exactitud": cvtab["accuracy_media"].map("{:.3f}".format),
    })
    t1.to_csv(f"{a.out}/tabla1_formato_articulo.csv", index=False)
    t2 = tt[["Modelo", "accuracy", "precision", "recall", "f1", "roc_auc",
             "t_entrenamiento_s"]].round(3)
    t2.columns = ["Condición o modelo", "Exactitud", "Precisión", "Recall", "F1-Score",
                  "ROC-AUC", "t entren. (s)"]
    t2.to_csv(f"{a.out}/tabla2_formato_articulo.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n--- Tabla 1: Validación cruzada de 10 pliegues (entrenamiento; SMOTE dentro de cada pliegue) ---")
    print(t1.to_string(index=False))
    print("\n--- Tabla 2: Conjunto de prueba independiente (20 %) ---")
    print(t2.to_string(index=False))
    print(f"\nListo. Archivos en ./{a.out}/ - envíame los .csv, la figura y esta salida.")


if __name__ == "__main__":
    main()