
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)


try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# 1. Load data
DATA_FILENAME = 'StudentsPerformance.csv'
DATA_URL = 'https://raw.githubusercontent.com/OBeyMe/Students-Performance/master/StudentsPerformance.csv'

data_path = Path(__file__).resolve().parent / DATA_FILENAME

if data_path.exists():
    df = pd.read_csv(data_path)
else:
    print(f"Local file {data_path} not found. Loading from {DATA_URL}")
    df = pd.read_csv(DATA_URL)
print("Loaded rows:", df.shape[0], "columns:", df.shape[1])
df.head()


# 2. Quick EDA 
print(df.info())
print(df.describe(include='all'))

# show distributions
plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
sns.histplot(df['math score'], bins=20, kde=True).set(title='Math score')

plt.subplot(1,3,2)
sns.histplot(df['reading score'], bins=20, kde=True).set(title='Reading score')

plt.subplot(1,3,3)
sns.histplot(df['writing score'], bins=20, kde=True).set(title='Writing score')

plt.tight_layout()
plt.show()

# correlation between the three scores
corr = df[['math score','reading score','writing score']].corr()
print("Correlation matrix:\n", corr)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Score correlations')
plt.show()

# boxplot: test preparation
plt.figure(figsize=(8,4))
sns.boxplot(x='test preparation course', y='math score', data=df)
plt.title('Test prep vs math score')
plt.show()


# 3. Target engineering — choose regression or classification
# Option A (Regression): target = average of three scores -> numeric "understanding"
df['avg_score'] = df[['math score','reading score','writing score']].mean(axis=1)

# Option B (Classification): binary label: understood (1) or needs improvement (0)
# adjust threshold here if you want stricter/looser definition
THRESHOLD = 70.0
df['understood'] = (df['avg_score'] >= THRESHOLD).astype(int)

print("Understood distribution:\n", df['understood'].value_counts(normalize=True))


# 4. Feature choice
# i've show two scenarios:
#  A) Predict avg_score from demographics & test prep only (no raw scores) -> realistic if you don't have prior scores
#  B) Predict avg_score from the three scores (this is trivial since avg is computed from them) -> usually avoid for 'understanding' prediction
# i'll implement A (demographics -> predict understanding)
features_demographic = ['gender','race/ethnicity','parental level of education','lunch','test preparation course']

X = df[features_demographic].copy()
y_reg = df['avg_score']         # regression numeric
y_clf = df['understood']        # binary classification

# 5. Preprocessing pipeline
try:
    cat_transformer = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
except TypeError:
    cat_transformer = OneHotEncoder(drop='first', handle_unknown='ignore', sparse=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', cat_transformer, features_demographic),
    ],
    remainder='drop'
)


# 6. Train/test split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42, stratify=None)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# 7A. Regression model (Random Forest + Gradient Boosting + Linear)
regressors = {
    'LinearRegression': LinearRegression(),
    'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, random_state=42)
}
if XGBOOST_AVAILABLE:
    regressors['XGBoost'] = XGBRegressor(n_estimators=200, eval_metric='rmse', use_label_encoder=False, random_state=42)

reg_results = {}
for name, model in regressors.items():
    pipe = Pipeline(steps=[('pre', preprocessor), ('model', model)])
    pipe.fit(X_train_reg, y_train_reg)
    preds = pipe.predict(X_test_reg)
    reg_results[name] = {
        'MAE': mean_absolute_error(y_test_reg, preds),
        'MSE': mean_squared_error(y_test_reg, preds),
        'R2': r2_score(y_test_reg, preds)
    }
    print(f"Regression {name}: MAE={reg_results[name]['MAE']:.3f}, MSE={reg_results[name]['MSE']:.3f}, R2={reg_results[name]['R2']:.3f}")


# 7B. Classification model (Random Forest + Logistic + Gradient Boosting)
classifiers = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=42)
}
if XGBOOST_AVAILABLE:
    classifiers['XGBoost'] = XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='logloss', random_state=42)

clf_results = {}
for name, model in classifiers.items():
    pipe = Pipeline(steps=[('pre', preprocessor), ('model', model)])
    pipe.fit(X_train_clf, y_train_clf)
    preds = pipe.predict(X_test_clf)
    proba = pipe.predict_proba(X_test_clf)[:,1] if hasattr(pipe.named_steps['model'], "predict_proba") else None
    clf_results[name] = {
        'accuracy': accuracy_score(y_test_clf, preds),
        'precision': precision_score(y_test_clf, preds, zero_division=0),
        'recall': recall_score(y_test_clf, preds, zero_division=0),
        'f1': f1_score(y_test_clf, preds, zero_division=0),
        'roc_auc': roc_auc_score(y_test_clf, proba) if proba is not None else None
    }
    print(f"Classifier {name}: accuracy={clf_results[name]['accuracy']:.3f}, precision={clf_results[name]['precision']:.3f}, recall={clf_results[name]['recall']:.3f}, f1={clf_results[name]['f1']:.3f}, roc_auc={clf_results[name]['roc_auc']}")


# 8. Confusion Matrix & Classification Report (choose your best classifier)
best_clf_name = max(clf_results, key=lambda k: clf_results[k]['f1'])
print("Best classifier by F1:", best_clf_name)
best_clf_pipe = Pipeline(steps=[('pre', preprocessor), ('model', classifiers[best_clf_name])])
best_clf_pipe.fit(X_train_clf, y_train_clf)
preds_best = best_clf_pipe.predict(X_test_clf)
print("Classification report:\n", classification_report(y_test_clf, preds_best))
cm = confusion_matrix(y_test_clf, preds_best)
sns.heatmap(cm, annot=True, fmt='d')
plt.title(f'Confusion Matrix - {best_clf_name}')
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.show()


# 9. Feature importance (for tree-based models)
def get_feature_names_from_preprocessor(preprocessor):
    # only one transformer (OneHotEncoder) used here
    cat = preprocessor.named_transformers_['cat']
    return cat.get_feature_names_out(features_demographic)

if hasattr(best_clf_pipe.named_steps['model'], 'feature_importances_'):
    feat_names = get_feature_names_from_preprocessor(preprocessor)
    importances = best_clf_pipe.named_steps['model'].feature_importances_
    fi = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    print("Top feature importances:\n", fi.head(10))
    fi.head(10).plot(kind='barh')
    plt.gca().invert_yaxis()
    plt.title('Feature importances')
    plt.show()
else:
    print("Best classifier does not expose feature_importances_ (try tree-based).")


# 10. Save best models
joblib.dump(best_clf_pipe, 'best_understanding_classifier.joblib')
print("Saved classifier -> best_understanding_classifier.joblib")

# Also save the best regression model (pick based on R2)
best_reg_name = max(reg_results, key=lambda k: reg_results[k]['R2'])
best_reg_model = regressors[best_reg_name]
best_reg_pipe = Pipeline(steps=[('pre', preprocessor), ('model', best_reg_model)])
best_reg_pipe.fit(X_train_reg, y_train_reg)
joblib.dump(best_reg_pipe, 'best_understanding_regressor.joblib')
print("Saved regressor -> best_understanding_regressor.joblib")


# 11. Quick function to predict on new students
def predict_understanding(demo_dict, clf_path='best_understanding_classifier.joblib'):
    """
    demo_dict: e.g. {
       'gender':'female',
       'race/ethnicity':'group B',
       'parental level of education':"bachelor's degree",
       'lunch':'standard',
       'test preparation course':'completed'
    }
    """
    pipe = joblib.load(clf_path)
    X_new = pd.DataFrame([demo_dict])
    pred_label = pipe.predict(X_new)[0]
    proba = pipe.predict_proba(X_new)[0,1] if hasattr(pipe.named_steps['model'],"predict_proba") else None
    return pred_label, proba

# Example:
sample = {
    'gender':'female',
    'race/ethnicity':'group B',
    "parental level of education":"some college",
    'lunch':'standard',
    'test preparation course':'none'
}
print("Sample prediction (understood=1):", predict_understanding(sample))


