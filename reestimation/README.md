# Reproducing the results

```bash
pip install -r requirements.txt
python run.py            # reads ../data/sleep_health_lifestyle.csv, writes results/sleep_results.json (about 25 seconds)
python make_figures.py   # writes results/figures/
```

`run.py` covers the duplicate audit, two-way tables, risk and odds ratios with a bootstrap over profiles, χ² and clustered Wald tests, LPM, logit, probit and Firth logit, a linear-programming check for separation, repeated cross-validation by row and by profile, Brier comparisons and a multinomial logit. Seed: 2024.
