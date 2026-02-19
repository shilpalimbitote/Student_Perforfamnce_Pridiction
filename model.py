import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Load Dataset
# -------------------------------
try:
    data = pd.read_csv("student_data.csv")
except FileNotFoundError:
    print("Error: student_data.csv file not found")
    exit()

# -------------------------------
# Validate Required Columns
# -------------------------------
required_columns = ['marks', 'attendance', 'study_hours', 'result']

for col in required_columns:
    if col not in data.columns:
        raise ValueError(f"Missing column: {col}")

# -------------------------------
# Encode Result Column
# -------------------------------
data['result_encoded'] = data['result'].map({'Fail': 0, 'Pass': 1})

# Remove rows with missing values
data = data.dropna()

# -------------------------------
# Features and Target
# -------------------------------
FEATURES = ['marks', 'attendance', 'study_hours']

X = data[FEATURES]
y = data['result_encoded']

# -------------------------------
# Train-Test Split (Stratified)
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# Train Model
# -------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# Model Evaluation
# -------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.2f}")

# -------------------------------
# Save Model and Features
# -------------------------------
joblib.dump(model, "student_model.pkl")
joblib.dump(FEATURES, "features.pkl")

print("Model saved successfully")
 model.py