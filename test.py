import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn import tree
import joblib

# Load the  dataset
df = pd.read_csv("cat_disease_dataset.csv")

# List all possible symptoms
all_symptoms = [
    "Vomiting", "Lethargy", "Fever", "Loss of Appetite", "Diarrhea",
    "Skin Lesions", "Hair Loss", "Scratching", "Itching", "Excessive Thirst",
    "Weight Loss", "Frequent Urination", "Red Eyes", "Coughing", "Sneezing",
    "Eye Discharge", "Abdominal Pain", "Drooling", "Bad Breath", "Jaundice"
]

# Binary encode symptoms
for symptom in all_symptoms:
    df[symptom] = df[["Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4"]].apply(
        lambda row: int(symptom in row.values), axis=1
    )

# Encode duration as numeric
duration_mapping = {
    "1 day": 1, "2 days": 2, "3 days": 3, "4 days": 4, "5 days": 5, "6 days": 6,
    "1 week": 7, "2 weeks": 14, "1 month": 30
}
df["Duration_Encoded"] = df["Duration"].map(duration_mapping)

# Features and target
X = df[all_symptoms + ["Duration_Encoded"]]
y = df["Disease_Prediction"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Decision Tree
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Decision Tree Accuracy: {accuracy*100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# ----- Save the model -----
joblib.dump(clf, "cat_disease_decision_tree_model.pkl")
print("Model saved as 'cat_disease_decision_tree_model.pkl'")
