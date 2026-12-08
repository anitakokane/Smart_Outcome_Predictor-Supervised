# Smart Outcome Predictor: Ensemble Learning Project

Predicting student course completion (classification) and final score (regression) with ensemble learning methods: Bagging, Boosting, Voting and Stacking.

## Dataset

`Smart_Outcome_Predictor_Dataset_5200.csv`: 5,200 students, 19 columns.

| Group | Columns |
|---|---|
| Demographics | `age`, `country_region`, `device_type`, `education_background` |
| Course info | `course_level`, `course_category`, `course_start_date`, `week_of_year` |
| Engagement | `sessions`, `time_spent_hours`, `videos_watched`, `quiz_attempts`, `assignments_submitted`, `forum_posts` |
| Assessment | `avg_quiz_score`, `attendance_rate` |
| Targets | `completion_status` (0 = Not Completed, 1 = Completed), `final_score` (0-100) |

Missing values: `time_spent_hours` (112), `avg_quiz_score` (81), `attendance_rate` (80).

## Approach

1. **Features and targets**
   - Both tasks use the same features.
   - `student_id` (identifier) and `course_start_date` (`week_of_year` already covers it) are dropped.
   - `final_score` is excluded from the classification features, and `completion_status` from the regression features, to avoid **target leakage**.
2. **Train-test split:** 80/20, `random_state=42`. The classification split is stratified on `completion_status`.
3. **Preprocessing:** median imputation and `StandardScaler` for numeric columns, `OneHotEncoder` for categorical columns. It is fitted on the training data only.
4. **Models**
   - Bagging: Bagging Classifier and Regressor
   - Baseline: Decision Tree (depth 5 classifier, depth 6 regressor)
   - Boosting: AdaBoost, Gradient Boosting, LightGBM, XGBoost
   - Voting: Voting Classifier (hard and soft)
   - Stacking: Stacking Classifier and Regressor

## Notebook structure

| Part | Content |
|---|---|
| A | Theory questions on ensemble learning |
| B | Data understanding, train-test split, preprocessing |
| C | Bagging vs single Decision Tree |
| D | AdaBoost, Gradient Boosting, LightGBM, XGBoost |
| E | Voting and Stacking |
| F | Model evaluation and comparison |
| G | Final analysis and report |

## Results

Scores on the test set (from a rerun of the notebook; small differences in the last decimals are possible).

**Classification**

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Decision Tree (depth 5) | 0.703 | 0.521 | 0.755 |
| Bagging | 0.712 | 0.590 | 0.760 |
| Gradient Boosting | 0.712 | 0.596 | 0.761 |
| LightGBM | 0.719 | 0.598 | 0.762 |
| Voting (soft) | 0.735 | 0.600 | 0.787 |
| AdaBoost | 0.737 | 0.607 | 0.785 |
| Stacking | 0.737 | 0.618 | 0.793 |
| **XGBoost** | **0.739** | **0.630** | 0.784 |

**Regression**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree (depth 6) | 8.683 | 10.741 | 0.382 |
| AdaBoost | 8.248 | 10.232 | 0.440 |
| Bagging | 7.931 | 9.921 | 0.473 |
| LightGBM | 7.940 | 9.874 | 0.478 |
| XGBoost | 7.909 | 9.826 | 0.483 |
| Gradient Boosting | 7.859 | 9.809 | 0.485 |
| **Stacking** | **7.764** | **9.693** | **0.497** |

## Key findings

- Ensemble methods clearly beat a single Decision Tree in both tasks.
- Boosting gave the best single models. XGBoost was the most stable, and LightGBM trained the fastest (about 12-17 times faster than Gradient Boosting here).
- Soft voting was slightly better than hard voting.
- Stacking gave the best regression result.
- **Recommendation:** XGBoost for course completion, and the Stacking Regressor for final score. XGBoost is a simpler alternative for regression (R² 0.483).
- Scores are moderate for every model. The features have limited predictive power, so the data limits performance more than the algorithm does.

## How to run

```bash
pip install pandas scikit-learn lightgbm xgboost matplotlib jupyter
jupyter notebook Project_5.ipynb
```

Update the dataset path in the `pd.read_csv(...)` cell to where the CSV is saved, then run all cells from the top. The preprocessing cells overwrite `c_x_train` and `r_x_train`, so use **Restart and run all** rather than re-running single cells.

## Requirements

Python 3.9+, pandas, scikit-learn (1.4 or newer for `root_mean_squared_error`), lightgbm, xgboost.
