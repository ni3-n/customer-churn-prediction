"""SHAP explanations for the saved model."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split

from preprocess import MODEL_PATH, REPORTS, load_xy

pipe = joblib.load(MODEL_PATH)
X, y = load_xy()
_, X_te, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_te = X_te.sample(min(500, len(X_te)), random_state=0)

Xt = pipe[:-1].transform(X_te)
names = pipe.named_steps["prep"].get_feature_names_out()
clf = pipe.named_steps["clf"]
explainer = shap.LinearExplainer(clf, Xt) if hasattr(clf, "coef_") else shap.TreeExplainer(clf)
sv = explainer.shap_values(Xt)
if isinstance(sv, list):
    sv = sv[1]
if getattr(sv, "ndim", 2) == 3:
    sv = sv[:, :, 1]

REPORTS.mkdir(exist_ok=True)
shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
plt.tight_layout(); plt.savefig(REPORTS / "shap_summary.png", dpi=150); plt.close()
shap.summary_plot(sv, Xt, feature_names=names, plot_type="bar", show=False, max_display=15)
plt.tight_layout(); plt.savefig(REPORTS / "shap_bar.png", dpi=150); plt.close()
print("Saved reports/shap_summary.png and reports/shap_bar.png")
