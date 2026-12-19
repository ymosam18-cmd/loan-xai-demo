"""Loan XAI demo: model chalata hai aur site/ folder mein static webpage banata hai (Netlify ke liye)."""
import html
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CITY_EFFECT = 0.0   # 0.0 = noise, 0.6 = bias experiment
OUT = Path("site")
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
n = 1500
income_lakhs = rng.normal(8.0, 3.0, n).clip(2.0, 25.0)
credit_score = rng.normal(700, 65, n).clip(500, 850)
debt_ratio = rng.uniform(0.05, 0.75, n)
late_payments = rng.poisson(0.8, n).clip(0, 6)
city_code = rng.integers(0, 10, n)

score = (0.18 * (income_lakhs - 8) + 0.022 * (credit_score - 700)
         - 3.2 * (debt_ratio - 0.35) - 0.65 * late_payments
         + CITY_EFFECT * (city_code - 4.5) + rng.normal(0, 0.8, n))
approved = (score > 0).astype(int)

df = pd.DataFrame({"income_lakhs": income_lakhs, "credit_score": credit_score,
                   "debt_ratio": debt_ratio, "late_payments": late_payments,
                   "city_code": city_code})
features = list(df.columns)
X_train, X_test, y_train, y_test = train_test_split(
    df, approved, test_size=0.25, random_state=42, stratify=approved)

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test))
lr_coefs = pd.Series(lr[-1].coef_[0], index=features)

rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

sv = shap.TreeExplainer(rf)(X_test)
vals, base = sv.values, sv.base_values
sv1 = vals[:, :, 1] if vals.ndim == 3 else vals
b1 = base[:, 1] if vals.ndim == 3 else base

idx = 0
row = X_test.iloc[idx]
prob = rf.predict_proba(X_test.iloc[[idx]])[0, 1]
imp = pd.Series(np.abs(sv1).mean(axis=0), index=features).sort_values(ascending=False)

shap.summary_plot(sv1, X_test, show=False)
plt.tight_layout(); plt.savefig(OUT / "shap_summary.png", dpi=130); plt.close()
shap.plots.waterfall(shap.Explanation(values=sv1[idx], base_values=b1[idx],
                     data=row.values, feature_names=features), show=False)
plt.tight_layout(); plt.savefig(OUT / "shap_waterfall.png", dpi=130); plt.close()

def table(rows, head):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{tr}</table>"

lr_t = table([(k, f"{v:+.3f}") for k, v in lr_coefs.items()], ["Feature", "Weight (scaled)"])
imp_t = table([(k, f"{v:.3f}") for k, v in imp.items()], ["Feature", "Mean |SHAP|"])
app_t = table([(k, f"{row[k]:.2f}") for k in features], ["Feature", "Value"])
shap_t = table([(f, f"{v:+.3f}") for f, v in zip(features, sv1[idx])], ["Feature", "SHAP value"])

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval XAI Demo</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1f2933}}
h1{{margin-bottom:.2rem}} .sub{{color:#52606d;margin-top:0}}
table{{border-collapse:collapse;margin:.5rem 0 1rem}} td,th{{border:1px solid #cbd2d9;padding:.35rem .8rem;text-align:left}}
th{{background:#f0f4f8}} img{{max-width:100%;border:1px solid #e4e7eb;border-radius:6px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}}
.card{{background:#f8fafc;border:1px solid #e4e7eb;border-radius:8px;padding:1rem}}
.big{{font-size:1.8rem;font-weight:700}}
</style></head><body>
<h1>Loan Approval XAI Demo</h1>
<p class="sub">Interpretability (Logistic Regression) vs Explainability (Random Forest + SHAP). Synthetic data, 1500 applicants, CITY_EFFECT = {CITY_EFFECT}.</p>
<div class="grid">
<div class="card"><div>Logistic Regression accuracy</div><div class="big">{lr_acc:.3f}</div></div>
<div class="card"><div>Random Forest accuracy</div><div class="big">{rf_acc:.3f}</div></div></div>
<h2>1. Glass-box: Logistic Regression weights</h2>{lr_t}
<h2>2. Black-box + SHAP: global importance</h2>{imp_t}
<img src="shap_summary.png" alt="SHAP summary plot">
<h2>3. One applicant (#{idx}): predicted approval probability {prob:.2f}</h2>
<div class="grid"><div>{app_t}</div><div>{shap_t}</div></div>
<p>Base value {b1[idx]:.3f} + sum of SHAP values {sv1[idx].sum():+.3f} = {b1[idx] + sv1[idx].sum():.3f}</p>
<img src="shap_waterfall.png" alt="SHAP waterfall plot">
</body></html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
print(f"LR acc {lr_acc:.3f} | RF acc {rf_acc:.3f}")
print(lr_coefs.round(3).to_dict())
print(imp.round(3).to_dict())
print("check:", round(b1[idx] + sv1[idx].sum(), 3), "vs prob", round(prob, 3))
