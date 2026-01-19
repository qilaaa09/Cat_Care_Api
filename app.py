import joblib
import pandas as pd
from flask import Flask, request, jsonify

# --- Model Artifacts from cat_disease_decision_tree_model.pkl ---

# These are the 21 features (symptoms) the model expects, in order.
FEATURE_NAMES = [
    'Vomiting', 'Lethargy', 'Fever', 'Loss of Appetite', 'Diarrhea',
    'Skin Lesions', 'Hair Loss', 'Scratching', 'Itching', 'Excessive Thirst',
    'Weight Loss', 'Frequent Urination', 'Red Eyes', 'Coughing', 'Sneezing',
    'Eye Discharge', 'Abdominal Pain', 'Drooling', 'Bad Breath', 'Jaundice',
    'Duration_Encoded'
]

# These are the 13 classes (diseases) the model predicts.
CLASS_NAMES = [
    'Cat Skin Infection', 'Conjunctivitis', 'Dental Disease', 'Diabetes Mellitus',
    'Feline Immunodeficiency Virus', 'Feline Infectious Peritonitis',
    'Feline Leukemia Virus', 'Feline Panleukopenia',
    'Feline Upper Respiratory Infection', 'Feline Viral Rhinotracheitis',
    'Food Poisoning', 'Liver Disease', 'Pancreatitis'
]

# --- Flask App Setup ---
app = Flask(__name__)

# Load the Decision Tree Model
try:
    model = joblib.load('cat_disease_decision_tree_model.pkl')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    # 1. Get data from the POST request
    try:
        data = request.get_json(force=True)
        # FIX: Reads key 'symptoms' to match the client's PredictionRequest.java
        symptoms = data.get('symptoms')

    except Exception as e:
        return jsonify({'error': f'Invalid JSON input: {e}'}), 400

    # 2. Basic validation: check if 21 features were provided
    if not symptoms or len(symptoms) != len(FEATURE_NAMES):
        return jsonify({
            'error': f'Expected {len(FEATURE_NAMES)} features, but received {len(symptoms) if symptoms else 0}.',
            'expected_features': FEATURE_NAMES
        }), 400

    # 3. Convert the list of symptoms into a DataFrame for the model
    try:
        # Explicitly cast to float for model compatibility
        input_df = pd.DataFrame([symptoms], columns=FEATURE_NAMES, dtype=float)

        # 4. Make prediction
        # FIX: The model returns the string disease name directly. No int() cast needed.
        predicted_disease = model.predict(input_df)[0]

        # 5. Return the result
        return jsonify({
            'prediction': predicted_disease
        })

    except Exception as e:
        # Catch any unhandled error during prediction/processing
        print(f"Prediction Error Trace: {e}")
        return jsonify({'error': f'Internal Prediction Crash: {e}'}), 500


if __name__ == '__main__':
    # Use 0.0.0.0 for accessibility from external devices (like an Android phone/emulator)
    app.run(host='0.0.0.0', port=5000, debug=True)