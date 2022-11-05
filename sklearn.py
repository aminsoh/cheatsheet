# ##### Scikit-learn #####

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# # Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# # Pipeline
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])
pipe.fit(X_train, y_train)
print(classification_report(y_test, pipe.predict(X_test)))

# # Grid search
param_grid = {
    'clf__n_estimators': [100, 200, 500],
    'clf__max_depth': [5, 10, None],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
grid.fit(X_train, y_train)
print(grid.best_params_)

# # Save/load
import joblib
joblib.dump(pipe, 'model.joblib')

# # Randomized search
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
param_dist = {
    'clf__n_estimators': randint(50, 500),
    'clf__max_depth': [5, 10, 20, None],
}
rs = RandomizedSearchCV(pipe, param_dist, n_iter=50, cv=5, n_jobs=-1, random_state=42)
rs.fit(X_train, y_train)

# # Permutation importance
from sklearn.inspection import permutation_importance
result = permutation_importance(pipe, X_test, y_test, n_repeats=10, random_state=42)
