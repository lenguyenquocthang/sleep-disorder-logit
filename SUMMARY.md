# One-page summary

**Question.** Which factors are related to sleep disorder in the Sleep Health and Lifestyle dataset, do LPM, logit and probit differ, and which model predicts well on unseen profiles?

**Data and method.** 374 rows of synthetic data. Risk and odds ratios, χ² and clustered Wald tests, LPM, logit, probit and Firth logit; standard errors and cross-validation are based on 109 distinct profiles.

**Finding 1.** All four factors are related to sleep state. BMI is the strongest (Cramér's V 0.81); once it is included, sleep duration is insignificant.

**Finding 2.** LPM, logit and probit classify identically. The data are quasi-completely separated, so two logit coefficients are not finite; Firth estimation solves this.

**Finding 3.** Splitting by row overstates performance: the AUC of the three-factor model is 0.822 by row and 0.780 by profile.

**Finding 4.** On unseen profiles, BMI alone is right 90.6% of the time, against 74.2% for the three-factor model and 90.7% for the extended model.

**Implication.** Find the independent unit before testing or splitting, compare with a simple benchmark, and treat very large logit coefficients as a sign of separation. The data are synthetic and support no medical conclusion.
