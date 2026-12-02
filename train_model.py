import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("campus_data.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

X = df[
    [
        "location",
        "day_of_week",
        "hour",
        "temperature",
        "weather",
        "exam_week",
        "event"
    ]
]

X = pd.get_dummies(X)

y = df["crowd_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)


print("\nTraining the model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

with open("campus_model.pkl", "wb") as file:
    pickle.dump(
        {
            "model": model,
            "columns": X.columns.tolist()
        },
        file
    )

print("\nModel saved as campus_model.pkl")