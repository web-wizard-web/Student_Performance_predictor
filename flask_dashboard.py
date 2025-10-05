import joblib
import numpy as np
from flask import Flask, request, render_template

# --- Configuration and Loading ---
# Initialize the Flask application
app = Flask(__name__)

# Load model, scaler, and label encoders globally
try:
    # Ensure these files are in the same directory as this script
    model = joblib.load("logistic_regression_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    class_encoder = label_encoders.get('class_name')
    
    if class_encoder is None:
         # Fallback if 'class_name' key is missing, though the file implies it's there
         print("Warning: 'class_name' encoder not found in label_encoders.pkl.")

except FileNotFoundError as e:
    print(f"Error: Required file not found: {e.filename}. Please check your file structure.")
    model, scaler, class_encoder = None, None, None
except Exception as e:
    print(f"An unexpected error occurred while loading files: {e}")
    model, scaler, class_encoder = None, None, None

# Define available classes for the HTML dropdown
AVAILABLE_CLASSES = list(class_encoder.classes_) if class_encoder else ["FY", "SY", "TY"]


@app.route('/', methods=['GET', 'POST'])
def dashboard():
    """
    Handles the GET request (to display the form) and 
    the POST request (to process the prediction).
    """
    
    # Initialize variables for the template
    prediction_result = None
    prediction_status = None
    failed_subjects = []
    
    if not all([model, scaler, class_encoder]):
        # Render the template with an error message if model loading failed
        return render_template('index.html', error_message="Model loading failed. Check server logs.", classes=AVAILABLE_CLASSES)

    if request.method == 'POST':
        try:
            # 1. Extract Inputs from Form Data
            # Note: request.form.get() is used for input from HTML forms
            cp_total = int(request.form.get('cp_total'))
            aj_total = int(request.form.get('aj_total'))
            se_total = int(request.form.get('se_total'))
            dw_total = int(request.form.get('dw_total'))
            
            previous_year_cgpa = float(request.form.get('previous_year_cgpa'))
            attendance = int(request.form.get('attendance'))
            hours_studied = int(request.form.get('hours_studied'))
            assignments_submitted = int(request.form.get('assignments_submitted'))
            class_name = request.form.get('class_name')

            # 2. Implement Failure/CGPA Calculation Logic
            subject_scores = [cp_total, aj_total, se_total, dw_total]
            calculated_total = sum(subject_scores)
            
            # Check for failure (score < 35 out of 105)
            any_failed = any(score < 35 for score in subject_scores)
            
            # Calculate CGPA
            calculated_cgpa = round((calculated_total / 420) * 10, 2) if not any_failed else 0.0

            # 3. Handle Failure Scenario (Bypass Prediction)
            if any_failed:
                prediction_status = 'fail'
                prediction_result = "Prediction not applicable due to subject failure(s)."
                if cp_total < 35: failed_subjects.append("Core Python")
                if aj_total < 35: failed_subjects.append("Advanced Java")
                if se_total < 35: failed_subjects.append("Software Engineering")
                if dw_total < 35: failed_subjects.append("Data Warehousing & Mining")
            
            # 4. Run Prediction
            else:
                # Encode the class_name using the loaded LabelEncoder
                if class_name not in class_encoder.classes_:
                    raise ValueError(f"Invalid class name: {class_name}")
                class_encoded = class_encoder.transform([class_name])[0]
                
                # Prepare and Scale Input Data (ORDER MUST MATCH TRAINING)
                input_data = [
                    cp_total, aj_total, se_total, dw_total,
                    calculated_total, calculated_cgpa,
                    previous_year_cgpa, attendance, hours_studied, assignments_submitted,
                    class_encoded
                ]

                # Reshape for the scaler and model (1 sample, N features)
                input_scaled = scaler.transform(np.array(input_data).reshape(1, -1))
                prediction = model.predict(input_scaled)

                if prediction[0] == 1:
                    prediction_status = 'pass'
                    prediction_result = "✅ The student is likely to Pass."
                else:
                    prediction_status = 'at_risk'
                    prediction_result = "❌ The student is at risk of Failing."

        except Exception as e:
            prediction_status = 'error'
            prediction_result = f"An input error occurred: {e}"

    # Render the HTML template, passing results and class options back
    return render_template(
        'index.html', 
        classes=AVAILABLE_CLASSES,
        prediction_result=prediction_result,
        prediction_status=prediction_status,
        failed_subjects=failed_subjects
    )


if __name__ == '__main__':
    # Running the Flask app on the default host and port
    app.run(debug=True)