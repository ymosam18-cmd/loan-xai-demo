import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------
# Experiment switch:
#   0.0 -> city_code sirf noise hai (SHAP importance ~0 honi chahiye)
#   0.3 -> city_code score mein bias ki tarah ghusa hai (SHAP pakadna chahiye)
# ---------------------------------------------------------------
CITY_EFFECT = 0.0

# 1. Synthetic tabular dataset
rng = np.random.default_rng(42)
n = 1500

income_lakhs = rng.normal(8.0, 3.0, n).clip(2.0, 25.0)
credit_score = rng.normal(700, 65, n).clip(500, 850)
debt_ratio = rng.uniform(0.05, 0.75, n)
late_payments = rng.poisson(0.8, n).clip(0, 6)
city_code = rng.integers(0, 10, n)  # experiment feature

score = (
    0.18 * (income_lakhs - 8)
    + 0.022 * (credit_score - 700)
    - 3.2 * (debt_ratio - 0.35)
    - 0.65 * late_payments
    + CITY_EFFECT * (city_code - 4.5)
    + rng.normal(0, 0.8, n)
)
approved = (score > 0).astype(int)

df = pd.DataFrame({
    "income_lakhs": income_lakhs,
    "credit_score": credit_score,
    "debt_ratio": debt_ratio,
    "late_payments": late_payments,
    "city_code": city_code,
})
features = list(df.columns)

X_train, X_test, y_train, y_test = train_test_split(
    df, approved, test_size=0.25, random_state=42, stratify=approved
)

# 2. Glass-box model (scaled, taaki coefficients fairly comparable hon)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
lr.fit(X_train, y_train)
print("LogisticRegression accuracy:", round(accuracy_score(y_test, lr.predict(X_test)), 3))

lr_coefs = pd.Series(lr[-1].coef_[0], index=features)
print("\nLinear weights (standardized features, comparable):")
for col, coef in lr_coefs.items():
    print(f"  {col:15s}: {coef:+.3f}")

# 3. Black-box model
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print("\nRandomForest accuracy:    ", round(accuracy_score(y_test, rf.predict(X_test)), 3))

# 4. SHAP on Random Forest
explainer = shap.TreeExplainer(rf)
shap_values = explainer(X_test)

# Different shap versions ke shapes handle karna
vals = shap_values.values
base = shap_values.base_values
if vals.ndim == 3:              # (samples, features, classes)
    sv_class1 = vals[:, :, 1]
    base_class1 = base[:, 1]
else:                           # (samples, features)
    sv_class1 = vals
    base_class1 = base

# Local explanation: ek applicant
idx = 0
row = X_test.iloc[idx]
prob = rf.predict_proba(X_test.iloc[[idx]])[0, 1]

print(f"\n--- Applicant #{idx} (Predicted approval prob: {prob:.2f}) ---")
print(row.round(3).to_dict())
print(f"Base value: {base_class1[idx]:.3f}")
for col, val in zip(features, sv_class1[idx]):
    print(f"  SHAP {col:15s}: {val:+.3f}")
print(f"Base + sum(SHAP) = {base_class1[idx] + sv_class1[idx].sum():.3f}  (prob ke barabar hona chahiye)")

# Global importance
global_imp = (
    pd.Series(np.abs(sv_class1).mean(axis=0), index=features)
    .sort_values(ascending=False)
)
print("\nGlobal SHAP importance (mean |SHAP|):")
print(global_imp.round(3))

# LR vs SHAP side by side (dono ko 0-1 scale par normalize)
compare = pd.DataFrame({
    "LR |coef| (scaled)": lr_coefs.abs() / lr_coefs.abs().sum(),
    "SHAP importance": global_imp / global_imp.sum(),
}).round(3)
print("\nLR vs SHAP (share of total):")
print(compare)

# 5. Plots (file mein save)
shap.summary_plot(sv_class1, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.close()

shap.plots.waterfall(
    shap.Explanation(
        values=sv_class1[idx],
        base_values=base_class1[idx],
        data=X_test.iloc[idx].values,
        feature_names=features,
    ),
    show=False,
)
plt.tight_layout()
plt.savefig("shap_waterfall.png", dpi=150)
plt.close()

print("\nSaved: shap_summary.png, shap_waterfall.png")
