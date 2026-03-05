import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt

# Generate Synthetic Dataset
np.random.seed(42)
data_size = 1000

temperature = np.random.uniform(15, 45, data_size)
humidity = np.random.uniform(20, 95, data_size)
aqi = np.random.uniform(30, 350, data_size)

risk = []
for t, h, a in zip(temperature, humidity, aqi):
    if a > 220 or t > 40:
        risk.append(2)  # High
    elif a > 130 or t > 30:
        risk.append(1)  # Medium
    else:
        risk.append(0)  # Low

df = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "aqi": aqi,
    "risk": risk
})

X = df[["temperature", "humidity", "aqi"]]
y = df["risk"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Feature Importance Graph
importance = model.feature_importances_
features = X.columns

plt.bar(features, importance)
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.close()

# Save Model
joblib.dump((model,accuracy), "climate_model.pkl")

print("Model trained successfully!")