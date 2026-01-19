import pandas as pd
import random

# Define diseases and their core symptoms
diseases_core_symptoms = {
    "Feline Panleukopenia": ["Fever", "Vomiting"],
    "Feline Upper Respiratory Infection": ["Sneezing", "Coughing"],
    "Food Poisoning": ["Vomiting", "Diarrhea"],
    "Cat Skin Infection": ["Itching", "Skin Lesions"],
    "Diabetes Mellitus": ["Weight Loss", "Excessive Thirst"],
    "Conjunctivitis": ["Red Eyes", "Eye Discharge"],
    "Feline Infectious Peritonitis": ["Abdominal Pain", "Fever"],
    "Dental Disease": ["Bad Breath", "Drooling"],
    "Liver Disease": ["Jaundice", "Lethargy"],
    "Feline Viral Rhinotracheitis": ["Sneezing", "Eye Discharge"],
    "Feline Leukemia Virus": ["Lethargy", "Fever"],
    "Pancreatitis": ["Abdominal Pain", "Vomiting"],
    "Feline Immunodeficiency Virus": ["Lethargy", "Loss of Appetite"]
}

# All possible symptoms
all_symptoms = [
    "Vomiting", "Lethargy", "Fever", "Loss of Appetite", "Diarrhea",
    "Skin Lesions", "Hair Loss", "Scratching", "Itching", "Excessive Thirst",
    "Weight Loss", "Frequent Urination", "Red Eyes", "Coughing", "Sneezing",
    "Eye Discharge", "Abdominal Pain", "Drooling", "Bad Breath", "Jaundice"
]

durations = ["1 day", "2 days", "3 days", "4 days", "5 days", "6 days", "1 week", "2 weeks", "1 month"]

# Generate dataset
data = []
rows_per_disease = 200

for disease, core_symptoms in diseases_core_symptoms.items():
    for _ in range(rows_per_disease):
        # Start with core symptoms
        symptoms = core_symptoms.copy()
        # Add 0-2 optional random symptoms
        optional_symptoms = random.sample([s for s in all_symptoms if s not in core_symptoms], random.randint(0, 2))
        symptoms += optional_symptoms
        random.shuffle(symptoms)
        # Fill up to 4 symptom columns
        while len(symptoms) < 4:
            symptoms.append("")
        # Random duration
        duration = random.choice(durations)
        row = ["Cat"] + symptoms[:4] + [duration, disease]
        data.append(row)

# Create DataFrame
columns = ["Animal_Type", "Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4", "Duration", "Disease_Prediction"]
df = pd.DataFrame(data, columns=columns)

# Save CSV
df.to_csv("cat_disease_dataset.csv", index=False)
print("Structured dataset generated: cat_disease_dataset.csv")
