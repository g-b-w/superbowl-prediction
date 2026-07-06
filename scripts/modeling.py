"""
Super Bowl Winner Prediction - Modeling (Python)
Transcribed from the team presentation
(Predicting_Super_Bowl_Winners_Using_Python.pptx, slides 14, 15, 16, 18, 19, 20).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score

# --- Import datasets ---
nfl_team_data = pd.read_csv("team_stats_2003_2023.csv")
superbowl_winners_data = pd.read_csv("NFL_Superbowl_winners_Final_Project_edited.csv")

# test to make sure import is correct
print(nfl_team_data.head())
print(superbowl_winners_data.head())

# --- Merge datasets for modeling ---
total_data = pd.merge(nfl_team_data, superbowl_winners_data, on='Season')
print(total_data)
print(total_data.info())

# --- Target features and target variable for modeling ---
X = total_data[['points_diff', 'yds_per_play_offense', 'penalties_yds', 'pass_yds',
                 'rush_yds', 'turnovers']]
y = total_data['SuperBowl Winner']

# --- Split into training and testing ---
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Logistic Regression
lr_model = LogisticRegression(max_iter=20000)
lr_model.fit(X_train, y_train)

# Train Random Forest classifier
rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)

# --- Find intercept and coefficients ---
print("The regression line intercept is", lr_model.intercept_)
print("The regression line coefficients are", lr_model.coef_)

# --- Logistic Regression predictions & evaluation ---
lr_predictions = lr_model.predict(X_test)

# Accuracy analysis of LR model
lr_accuracy = accuracy_score(y_test, lr_predictions)
print("Logistic Regression Accuracy:", lr_accuracy)

# Precision analysis of LR model
precision_lr = precision_score(y_test, lr_predictions, average='weighted', zero_division=0)
print("Logistic Regression Precision:", precision_lr)

# f1 analysis of LR model
f1_lr = f1_score(y_test, lr_predictions, average='weighted')
print("Logisitic Regression f1 score:", f1_lr)

# Create a DataFrame to display the actual and predicted Super Bowl winners
results_lr = pd.DataFrame({'Actual Winner': y_test, 'Predicted Winner': lr_predictions})

# Display the results
print(results_lr)

# --- Random Forest predictions & evaluation ---
rf_predictions = rf_model.predict(X_test)

# accuracy analysis of random forest
rf_accuracy = accuracy_score(y_test, rf_predictions)
print("Random Forest Accuracy:", rf_accuracy)

# precision analysis of random forest
precision_rf = precision_score(y_test, rf_predictions, average='weighted', zero_division=0)
print("Random Forest Precision:", precision_rf)

# f1 score analysis for RF
f1_rf = f1_score(y_test, rf_predictions, average='weighted')
print("Random Forest f1 Score:", f1_rf)

"""
RESULTS (from presentation):
  Logistic Regression — Accuracy: 0.3556 | Precision: 0.1837 | F1: 0.2412
  Random Forest       — Accuracy: 0.2444 | Precision: 0.1838 | F1: 0.1982
"""
