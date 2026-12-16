
### all_40 (n=40)

| trait | Pearson [95% bootstrap CI] | Spearman | MAE | RMSE | MAE const-50 | MAE ext.mean | RMSE const-50 | RMSE ext.mean |
|---|---|---|---|---|---|---|---|---|
| openness | 0.37 [-0.01, 0.65] | 0.42 | 7.3 | 9.0 | 13.1 | 8.0 | 15.7 | 9.3 |
| conscientiousness | -0.01 [-0.30, 0.32] | 0.01 | 7.4 | 9.4 | 9.0 | 7.4 | 11.2 | 9.0 |
| extraversion | 0.20 [-0.10, 0.46] | 0.16 | 11.0 | 13.0 | 12.9 | 6.7 | 14.7 | 8.6 |
| agreeableness | 0.40 [0.11, 0.64] | 0.38 | 11.0 | 13.1 | 10.5 | 8.3 | 12.8 | 9.9 |
| neuroticism | 0.29 [-0.05, 0.60] | 0.30 | 7.8 | 9.5 | 7.4 | 7.3 | 9.3 | 9.3 |
| macro | 0.25 [0.10, 0.40] | 0.25 | 8.9 | 10.8 | 10.6 | 7.5 | 12.7 | 9.2 |

### gender_m (n=20)

| trait | Pearson [95% bootstrap CI] | Spearman | MAE | RMSE | MAE const-50 | MAE ext.mean | RMSE const-50 | RMSE ext.mean |
|---|---|---|---|---|---|---|---|---|
| openness | 0.50 [-0.08, 0.87] | 0.48 | 7.1 | 9.0 | 13.6 | 8.0 | 16.2 | 9.2 |
| conscientiousness | 0.15 [-0.22, 0.50] | 0.14 | 7.8 | 9.7 | 9.5 | 8.1 | 12.1 | 9.6 |
| extraversion | 0.03 [-0.27, 0.36] | 0.10 | 10.9 | 12.9 | 14.3 | 6.7 | 16.1 | 8.5 |
| agreeableness | 0.44 [0.12, 0.69] | 0.41 | 10.8 | 12.5 | 12.5 | 8.2 | 14.8 | 10.2 |
| neuroticism | 0.33 [-0.29, 0.76] | 0.17 | 8.4 | 10.1 | 8.5 | 8.4 | 10.2 | 10.2 |
| macro | 0.29 [0.05, 0.49] | 0.26 | 9.0 | 10.8 | 11.7 | 7.9 | 13.9 | 9.6 |

### gender_f (n=20)

| trait | Pearson [95% bootstrap CI] | Spearman | MAE | RMSE | MAE const-50 | MAE ext.mean | RMSE const-50 | RMSE ext.mean |
|---|---|---|---|---|---|---|---|---|
| openness | 0.35 [-0.04, 0.77] | 0.51 | 7.6 | 8.9 | 12.6 | 8.0 | 15.1 | 9.4 |
| conscientiousness | -0.16 [-0.58, 0.36] | -0.12 | 7.1 | 9.1 | 8.6 | 6.7 | 10.3 | 8.4 |
| extraversion | 0.19 [-0.27, 0.54] | 0.13 | 11.1 | 13.1 | 11.5 | 6.6 | 13.1 | 8.6 |
| agreeableness | 0.14 [-0.35, 0.58] | 0.15 | 11.2 | 13.7 | 8.6 | 8.4 | 10.5 | 9.6 |
| neuroticism | 0.10 [-0.46, 0.59] | 0.05 | 7.1 | 8.9 | 6.3 | 6.3 | 8.2 | 8.2 |
| macro | 0.12 [-0.07, 0.33] | 0.14 | 8.8 | 10.7 | 9.5 | 7.2 | 11.5 | 8.8 |

### excluding_text_budget_exception_groups (n=38)

| trait | Pearson [95% bootstrap CI] | Spearman | MAE | RMSE | MAE const-50 | MAE ext.mean | RMSE const-50 | RMSE ext.mean |
|---|---|---|---|---|---|---|---|---|
| openness | 0.35 [-0.07, 0.65] | 0.39 | 7.4 | 9.1 | 13.1 | 8.0 | 15.7 | 9.4 |
| conscientiousness | 0.12 [-0.16, 0.37] | 0.09 | 7.1 | 9.0 | 8.8 | 7.6 | 11.0 | 9.2 |
| extraversion | 0.20 [-0.12, 0.47] | 0.14 | 11.3 | 13.2 | 13.2 | 6.7 | 15.0 | 8.6 |
| agreeableness | 0.45 [0.16, 0.67] | 0.43 | 10.7 | 12.7 | 10.4 | 8.3 | 12.7 | 10.0 |
| neuroticism | 0.33 [-0.03, 0.64] | 0.34 | 8.0 | 9.7 | 7.6 | 7.6 | 9.5 | 9.5 |
| macro | 0.29 [0.13, 0.43] | 0.28 | 8.9 | 10.7 | 10.6 | 7.6 | 12.8 | 9.3 |

### distribution (all 40)

| trait | ref mean (SD) [min-max] | pred mean (SD) [min-max] | SD ratio | bias [CI] | slope pred~ref | share pred in 40-60 |
|---|---|---|---|---|---|---|
| openness | 62.6 (9.4) [43.3-79.6] | 60.5 (2.5) [52-64] | 0.27 | -2.2 [-4.87, 0.46] | 0.10 | 0.53 |
| conscientiousness | 42.6 (8.6) [24.8-61.2] | 46.2 (1.9) [43-52] | 0.22 | 3.6 [0.98, 6.10] | -0.00 | 1.00 |
| extraversion | 38.0 (8.6) [19.9-56.3] | 47.8 (3.9) [40-56] | 0.45 | 9.7 [7.01, 12.23] | 0.09 | 1.00 |
| agreeableness | 41.8 (10.0) [21.5-62.3] | 51.2 (5.3) [42-60] | 0.53 | 9.4 [6.60, 12.18] | 0.21 | 1.00 |
| neuroticism | 47.8 (9.1) [27.1-67.3] | 51.8 (3.1) [46-60] | 0.34 | 3.9 [1.36, 6.60] | 0.10 | 1.00 |

### permutation evidence (one-sided, Monte-Carlo, Holm over 5 traits)

permutation_all_groups: macro r=0.25, p=0.0002; per trait r/p/p_holm: openness 0.37/0.0088/0.0352; conscientiousness -0.01/0.5177/0.5177; extraversion 0.20/0.1049/0.2098; agreeableness 0.40/0.0051/0.0255; neuroticism 0.29/0.0347/0.1041
permutation_within_gender: macro r=0.20, p=0.0025; per trait r/p/p_holm: openness 0.43/0.0026/0.0130; conscientiousness -0.03/0.5628/0.5628; extraversion 0.12/0.2354/0.4708; agreeableness 0.29/0.0378/0.1512; neuroticism 0.21/0.1031/0.3093
