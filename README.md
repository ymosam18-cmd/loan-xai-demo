# Loan Approval XAI Mini-Project

Interpretability vs Explainability on a synthetic loan dataset.

- Glass-box: Logistic Regression (scaled weights)
- Black-box: Random Forest
- Post-hoc explanation: SHAP (local + global)

## Run locally
```bash
pip install -r requirements.txt
python loan_xai_demo.py     # console output + PNG plots
python build_site.py        # builds site/index.html
```

## Experiment
Change `CITY_EFFECT` (0.0 = noise, 0.6 = bias) and see whether SHAP catches `city_code`.

## Deploy
`site/` is a static page deployed on Netlify (see `netlify.toml`).
