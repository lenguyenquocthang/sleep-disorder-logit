# Sleep Disorder and Lifestyle: Models for Categorical Data

A comparison of the linear probability model, logit, probit and Firth logit on the **Sleep Health and Lifestyle dataset (374 rows, synthetic data)**, with inference and cross-validation based on distinct profiles. Group study; part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/sleep-disorder-logit/) · [Scroll presentation](https://lenguyenquocthang.github.io/sleep-disorder-logit/presentation/) · [Research report](https://lenguyenquocthang.github.io/sleep-disorder-logit/report/)

> The data are synthetic. The results illustrate methods and support no medical conclusion.

## Method

$$\text{LPM: }\pi=x'\beta,\qquad \text{Logit: }\ln\frac{\pi}{1-\pi}=x'\beta,\qquad \text{Probit: }\pi=\Phi(x'\beta),\qquad \text{Firth: }\ell^*(\beta)=\ell(\beta)+\tfrac12\ln|I(\beta)|$$

The outcome is $y=1$ for insomnia or sleep apnea. Rows with the same value on all 11 explanatory variables form one profile. Standard errors are clustered by profile, and cross-validation (5 folds, 50 repetitions) keeps every profile in a single fold.

## Main findings

| Item | Result |
|---|---|
| Duplicates | 374 rows hold 109 profiles and 132 distinct records; 22 profiles carry more than one sleep state |
| Association | All four factors are related to sleep state; Cramér's V is 0.81 for BMI, 0.50 for sleep duration, 0.36 for quality and 0.33 for stress |
| LPM, logit, probit | Identical classification at a threshold of 0.5 (78.3% in sample); AIC 362.76 (logit) and 362.90 (probit) |
| Separation | Two cells contain a single outcome, so two logit coefficients are not finite; Firth estimation gives finite values |
| Extended model | Only BMI (OR 64.3, 95% CI 17.6–235.6) and high stress (OR 12.0, 1.9–74.8) are significant; on distinct records the BMI odds ratio is 10.0 |
| Splitting by row | The AUC of the three-factor model is 0.822 when split by row and 0.780 when split by profile |
| Unseen profiles | Accuracy is 74.2% for the three-factor model, 90.6% for BMI alone and 90.7% for the extended model |
| Extended model against BMI alone | Brier difference −0.004, 95% CI −0.013 to 0.003 |

| Model (AUC) | In sample | Split by row | Split by profile | 132 distinct records |
|---|---|---|---|---|
| Three factors | 0.845 | 0.822 | 0.780 | 0.695 |
| BMI only | 0.905 | 0.886 | 0.880 | 0.722 |
| BMI and three factors | 0.933 | 0.918 | 0.915 | 0.787 |
| Extended (BMI, stress, gender, age, sleep hours) | 0.935 | 0.927 | 0.922 | 0.798 |
| Extended and occupation | 0.933 | 0.922 | 0.917 | 0.800 |

## Limitations

Synthetic data; 109 independent profiles, so intervals are wide; BMI is closely tied to occupation (132 of the 145 rows for nurses, salespeople and teachers are overweight or obese); groups were chosen from the same data.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | Data file and notes |
| `reestimation/` | Python code, results (JSON) and figure |
| `SUMMARY.md` | One-page summary |

```bash
cd reestimation && pip install -r requirements.txt
python run.py
python make_figures.py
```

Academic analysis, not medical advice.
