# =============================
# 🐱 Cat Disease Prediction - Decision Tree Model (Auto SMOTE-safe)
# =============================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import warnings
from collections import Counter
import numpy as np

warnings.filterwarnings("ignore")

# === 1. Load both datasets ===
df1 = pd.read_csv("cleaned-animal-disease-prediction-2025-10-28.csv")
df2 = pd.read_csv("data.csv")

# Combine both datasets
data = pd.concat([df1, df2], ignore_index=True)

# === 2. Filter only cat data ===
data['Animal_Type'] = data['Animal_Type'].astype(str).str.lower()
data['AnimalName'] = data['AnimalName'].astype(str).str.lower()
cat_data = data[(data['Animal_Type'] == 'cat') | (data['AnimalName'] == 'cat')]

# === 3. Select relevant columns ===
X = cat_data.drop(columns=['Disease_Prediction', 'Animal_Type', 'AnimalName'], errors='ignore')
y = cat_data['Disease_Prediction']

# === 4. Encode categorical columns (symptoms) ===
label_encoders = {}
for column in X.columns:
    le = LabelEncoder()
    X[column] = le.fit_transform(X[column].astype(str))
    label_encoders[column] = le

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

# === 5. Check class distribution ===
class_counts = Counter(y)
print("📊 Original class distribution:", class_counts)

# Remove classes with only 1 sample
safe_classes = [cls for cls, count in class_counts.items() if count > 1]
X_safe = X[np.isin(y, safe_classes)]
y_safe = y[np.isin(y, safe_classes)]

# === 6. Dynamically adjust SMOTE neighbors ===
min_class_size = min(Counter(y_safe).values())
k_neighbors = min(5, min_class_size - 1) if min_class_size > 1 else 1

print(f"⚖️ Balancing dataset using SMOTE (k_neighbors={k_neighbors})... ({len(safe_classes)} safe classes kept)")

smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
X_resampled, y_resampled = smote.fit_resample(X_safe, y_safe)

# === 7. Split dataset ===
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# === 8. Train Decision Tree ===
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

# === 9. Evaluate ===
y_pred = model.predict(X_test)
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# === 10. Save Model ===
joblib.dump(model, "cat_disease_model.pkl")

print("\n💾 Model saved successfully!")
