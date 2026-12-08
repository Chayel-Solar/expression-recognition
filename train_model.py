import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

"""
Uploads dataset and trains model.
A graph will appear displaying the importance of each major facial feature.
There will also be a summary of the data with the dimensions and precision report.
"""

df = pd.read_csv("expressions.csv")

X = df.drop(columns=["label"])
y = df["label"]

print(X.shape)
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

print(importance.nlargest(10))

import matplotlib.pyplot as plt

importance.nlargest(10).sort_values().plot(kind="barh")

plt.title("Most important facial features")
plt.tight_layout()
plt.show()

joblib.dump(model, "expression_model.pkl")
