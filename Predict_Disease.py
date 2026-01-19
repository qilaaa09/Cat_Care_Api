import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import joblib


# ==============================================
# Step 1: Load Dataset and Define Unify Function
# ==============================================
def load_and_clean(file):
    """Loads CSV, normalizes column names."""
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


df1 = load_and_clean("cat_disease_dataset.csv")
df2 = load_and_clean("cat_only_with_disease.csv")
df3 = load_and_clean("Cat_Diseases_Symptoms_Expanded.csv")


def unify(df):
    """Unifies symptom and disease column names and pads missing symptoms."""
    rename_map = {}
    for col in df.columns:
        # Rename plural symptom columns (e.g., symptoms1) to singular (symptom_1)
        if col.startswith("symptoms") and len(col) == 9 and col[8:].isdigit():
            num = col.replace("symptoms", "")
            rename_map[col] = f"symptom_{num}"

    df = df.rename(columns=rename_map).rename(columns={"disease_prediction": "disease"})

    symptom_cols_present = [col for col in df.columns if col.startswith("symptom_") and col[8:].isdigit()]
    num_symptoms_present = len(symptom_cols_present)

    # Pad missing symptom columns up to symptom_6 with "none"
    for i in range(num_symptoms_present, 6):
        next_index = i + 1
        if f"symptom_{next_index}" not in df.columns:
            df[f"symptom_{next_index}"] = "none"

    required_cols = ["symptom_1", "symptom_2", "symptom_3", "symptom_4", "symptom_5", "symptom_6", "disease"]
    return df[required_cols]


# Concatenate all dataframes after unification
df = pd.concat([unify(df1), unify(df2), unify(df3)], ignore_index=True).copy()

# ==============================================
# Step 2: Disease Label Normalization (AGGRESSIVE CONSOLIDATION)
# ==============================================
df["disease"] = df["disease"].astype(str).str.lower().str.strip()

# Comprehensive mapping to reduce the number of unique classes dramatically
mapping = {
    # Respiratory Consolidation
    "feline herpesvirus": "respiratory infection", "feline rhinotracheitis": "respiratory infection",
    "feline viral rhinotracheitis": "respiratory infection",
    "feline viral rhinotracheitis (fhv-1) or calicivirus": "respiratory infection",
    "feline respiratory disease complex": "respiratory infection", "feline asthma": "respiratory infection",
    "upper respiratory infection": "respiratory infection",
    "feline upper respiratory infection": "respiratory infection",
    "feline calicivirus": "respiratory infection", "calicivirus": "respiratory infection",
    "cold": "respiratory infection",
    "flu": "respiratory infection", "feline chlamydiosis": "respiratory infection",
    "conjunctivitis": "respiratory infection",

    # GI Consolidation
    "panleukopenia": "gastrointestinal disease", "feline panleukopenia": "gastrointestinal disease",
    "feline panleukopenia (fpl) or severe gastroenteritis": "gastrointestinal disease",
    "gastroenteritis (general gi upset)": "gastrointestinal disease",
    "pancreatitis": "gastrointestinal disease", "intestinal parasites": "gastrointestinal disease",

    # Systemic/Chronic Consolidation (Largest group for complex or severe diseases)
    "felv": "severe systemic disease", "feline leukemia virus": "severe systemic disease",
    "feline infectious peritonitis": "severe systemic disease",
    "general systemic illness (e.g., hyperthyroidism or undiagnosed)": "severe systemic disease",
    "toxicity or severe neurological disorder": "severe systemic disease",
    "feline leukemia": "severe systemic disease", "feline panleukopenia virus": "severe systemic disease",
    "feline immunodeficiency virus": "severe systemic disease",
    "feline lower urinary tract disease (flutd)": "severe systemic disease",
    "feline lower urinary tract disease": "severe systemic disease",
    "bloody urine": "severe systemic disease", "neoplasia (cancer) or cutaneous disorder": "severe systemic disease",
    "rabies": "severe systemic disease", "heartworm": "severe systemic disease",
    "kidney disease": "severe systemic disease",
    "diabetes": "severe systemic disease", "cancer": "severe systemic disease",
    "feline infectious peritonitis (fip)": "severe systemic disease",
    "chronic kidney disease (ckd) or diabetes mellitus": "severe systemic disease",
    "congenital neuromuscular disorder": "severe systemic disease",

    # Skin Consolidation
    "dermatophytosis (ringworm) or allergic dermatitis": "skin disorder", "ringworm": "skin disorder",
    "skin lesions": "skin disorder", "flea allergy dermatitis": "skin disorder", "fungal infection": "skin disorder",
}

df["disease"] = df["disease"].replace(mapping)

# ==============================================
# Step 3: Remove duplicates & empty
# ==============================================
df = df.dropna().drop_duplicates().reset_index(drop=True)

# ==============================================
# Step 4: Filter single-sample classes (Crucial for stratification)
# ==============================================
disease_counts = df['disease'].value_counts()
# Keeps only classes that have at least 2 samples
minority_classes = disease_counts[disease_counts < 2].index.tolist()
df = df[~df['disease'].isin(minority_classes)].reset_index(drop=True)

# ==============================================
# Step 5: Encode Labels (y) and Features (X)
# ==============================================
le = LabelEncoder()
df["label"] = le.fit_transform(df["disease"])
y = df["label"]

X_cat = df[["symptom_1", "symptom_2", "symptom_3", "symptom_4", "symptom_5", "symptom_6"]]

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_encoded = ohe.fit_transform(X_cat)

# ==============================================
# Step 6: Train/Test Split
# ==============================================
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

# ==============================================
# Step 7: Train Model (Random Forest)
# ==============================================
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    # Balances the weights of classes, which is crucial for small, imbalanced datasets
    class_weight='balanced'
)
model.fit(X_train, y_train)

# ==============================================
# Step 8: Evaluation
# ==============================================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print("Accuracy:", accuracy)
print("===================================\n")

# Safe classification report
unique_labels = np.unique(y_test)
report = classification_report(
    y_test,
    y_pred,
    labels=unique_labels,
    target_names=le.inverse_transform(unique_labels),
    zero_division=0
)
print(report)

# ==============================================
# Step 9: Save Model and Encoders
# ==============================================
joblib.dump(model, "cat_disease_model_rf.pkl")
joblib.dump(le, "label_encoder.pkl")
joblib.dump(ohe, "one_hot_encoder.pkl")

print("\nRandom Forest Model, Label Encoder, and One-Hot Encoder Saved Successfully ✔✔✔\n")