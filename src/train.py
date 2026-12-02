"""Train + compare Logistic Regression, Random Forest, XGBoost with cross-validation."""
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from preprocess import MODEL_PATH, REPORTS, build_preprocessor, load_xy, prepare

RANDOM_STATE = 42


def make_pipe(clf):
    return Pipeline([("features", FunctionTransformer(prepare)),
                     ("prep", build_preprocessor()), ("clf", clf)])


def evaluate(pipe, X, y):
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def main():
    X, y = load_xy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": make_pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                          min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)),
        "XGBoost": make_pipe(XGBClassifier(eval_metric="logloss", scale_pos_weight=spw,
                                           random_state=RANDOM_STATE, n_jobs=-1)),
    }

    results, fitted = {}, {}
    for name, pipe in candidates.items():
        if name == "XGBoost":   # hyperparameter tuning
            space = {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [3, 4, 5],
                     "clf__learning_rate": [0.03, 0.05, 0.1], "clf__subsample": [0.7, 0.85, 1.0],
                     "clf__colsample_bytree": [0.7, 0.85, 1.0], "clf__min_child_weight": [1, 3, 5]}
            search = RandomizedSearchCV(pipe, space, n_iter=15, cv=3, scoring="roc_auc",
                                        random_state=RANDOM_STATE, n_jobs=-1)
            search.fit(X_tr, y_tr)
            pipe, cv_auc = search.best_estimator_, search.best_score_
            print("Best XGB params:", search.best_params_)
        else:
            cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="roc_auc", n_jobs=-1).mean()
            pipe.fit(X_tr, y_tr)
        results[name] = {"cv_roc_auc": float(cv_auc), **{k: float(v) for k, v in evaluate(pipe, X_te, y_te).items()}}
        fitted[name] = pipe
        print(f"{name:20s} CV AUC {cv_auc:.3f} | test: " +
              ", ".join(f"{k} {v:.3f}" for k, v in results[name].items() if k != "cv_roc_auc"))

    best = max(results, key=lambda n: results[n]["cv_roc_auc"])   # select on CV, not on the test set
    print("\nBest model (by CV ROC-AUC):", best)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(fitted[best], MODEL_PATH)
    REPORTS.mkdir(exist_ok=True)
    json.dump({"best_model": best, "results": results}, open(REPORTS / "metrics.json", "w"), indent=2)

    lines = ["| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |", "|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        lines.append(f"| {n} | {r['cv_roc_auc']:.3f} | {r['accuracy']:.3f} | {r['precision']:.3f} | "
                     f"{r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} |")
    (REPORTS / "metrics.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
