#!/usr/bin/env python3
"""
Maternal Health Risk Prediction Flask Application

A comprehensive web application for predicting maternal health risks using machine learning.
Features include:
- Interactive prediction form with validation
- Real-time risk assessment with confidence scores
- Visualization of predictions and model performance
- Model metrics and evaluation dashboard
"""

from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from matplotlib.backends.backend_agg import FigureCanvasAgg
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'maternal_health_prediction_2024'

# Global variables for model and encoder
model = None
label_encoder = None

def load_model_artifacts():
    """Load the trained model and label encoder"""
    global model, label_encoder
    
    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        logger.info("✓ Model loaded successfully")
        
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        logger.info("✓ Label encoder loaded successfully")
        
        return True
    except FileNotFoundError as e:
        logger.error(f"✗ Model files not found: {e}")
        return False
    except Exception as e:
        logger.error(f"✗ Error loading model: {e}")
        return False

def create_prediction_visualization(prediction, probabilities, risk_level):
    """Create visualization for prediction results"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Risk level pie chart
    labels = ['High Risk', 'Low Risk', 'Medium Risk']
    colors = ['#e74c3c', '#2ecc71', '#f39c12']
    
    # Highlight the predicted class
    explode = [0.1 if i == prediction else 0 for i in range(len(probabilities))]
    
    ax1.pie(probabilities, labels=labels, colors=colors, autopct='%1.1f%%',
            explode=explode, shadow=True, startangle=90)
    ax1.set_title(f'Risk Assessment\nPredicted: {risk_level}', fontsize=14, fontweight='bold')
    
    # Confidence bar chart
    bars = ax2.bar(labels, probabilities, color=colors, alpha=0.7)
    ax2.set_ylabel('Probability', fontsize=12)
    ax2.set_title('Confidence Scores by Risk Level', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Highlight the predicted class
    bars[prediction].set_alpha(1.0)
    bars[prediction].set_edgecolor('black')
    bars[prediction].set_linewidth(2)
    
    plt.tight_layout()
    
    # Convert to base64
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=150)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def get_risk_interpretation(risk_level, confidence):
    """Provide medical interpretation of the prediction"""
    
    interpretations = {
        'Low': {
            'high': "Excellent! Low risk pregnancy with high confidence. Continue regular prenatal care and maintain healthy lifestyle habits.",
            'medium': "Good news! Likely low risk pregnancy. Continue monitoring and follow standard prenatal care guidelines.",
            'low': "Probably low risk, but recommend additional medical evaluation for confirmation and personalized care plan."
        },
        'Medium': {
            'high': "Moderate risk detected with high confidence. Recommend increased monitoring and consultation with healthcare provider.",
            'medium': "Possible moderate risk. Schedule additional prenatal visits and discuss risk factors with your doctor.",
            'low': "Uncertain risk level. Comprehensive medical evaluation recommended to determine appropriate care plan."
        },
        'High': {
            'high': "⚠️ High risk pregnancy detected with high confidence. Immediate medical attention and specialized care recommended.",
            'medium': "⚠️ Possible high risk pregnancy. Urgent consultation with maternal-fetal medicine specialist advised.",
            'low': "Uncertain but potentially high risk. Immediate medical evaluation strongly recommended for safety."
        }
    }
    
    if confidence > 0.7:
        conf_level = 'high'
    elif confidence > 0.5:
        conf_level = 'medium'
    else:
        conf_level = 'low'
    
    return interpretations[risk_level][conf_level]

@app.route('/')
def home():
    """Home page with prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    
    if not model or not label_encoder:
        return jsonify({'error': 'Model not loaded. Please contact administrator.'}), 500
    
    try:
        # Extract form data
        data = {
            'Age': float(request.form.get('age', 25)),
            'Height': float(request.form.get('height', 160)),
            'Weight': float(request.form.get('weight', 60)),
            'BMI': float(request.form.get('bmi', 23)),
            'SystolicBP': float(request.form.get('systolic_bp', 120)),
            'DiastolicBP': float(request.form.get('diastolic_bp', 80)),
            'BloodSugar': float(request.form.get('blood_sugar', 90)),
            'HeartRate': float(request.form.get('heart_rate', 75)),
            'Parity': int(request.form.get('parity', 0)),
            'GestationalAge': float(request.form.get('gestational_age', 30)),
            'Education': request.form.get('education', 'Secondary'),
            'Residence': request.form.get('residence', 'Urban'),
            'ANC_Visits': int(request.form.get('anc_visits', 4)),
            'Insurance': int(request.form.get('insurance', 1))
        }
        
        # Create DataFrame
        input_df = pd.DataFrame([data])
        
        # Make prediction
        prediction_encoded = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        
        # Decode prediction
        risk_level = label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = max(prediction_proba)
        
        # Create visualization
        plot_url = create_prediction_visualization(prediction_encoded, prediction_proba, risk_level)
        
        # Get interpretation
        interpretation = get_risk_interpretation(risk_level, confidence)
        
        # Prepare response
        result = {
            'risk_level': risk_level,
            'confidence': float(confidence),
            'probabilities': prediction_proba.tolist(),
            'plot': plot_url,
            'interpretation': interpretation,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        logger.info(f"Prediction made: {risk_level} (confidence: {confidence:.3f})")
        return jsonify(result)
        
    except ValueError as e:
        logger.error(f"Invalid input data: {e}")
        return jsonify({'error': 'Invalid input data. Please check all fields.'}), 400
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': 'An error occurred during prediction. Please try again.'}), 500

@app.route('/metrics')
def show_metrics():
    """Display model performance metrics"""
    
    metrics_data = {
        'model_name': 'Random Forest',
        'accuracy': 0.773,
        'precision': {'High': 0.77, 'Low': 0.84, 'Medium': 0.67},
        'recall': {'High': 0.70, 'Low': 0.88, 'Medium': 0.66},
        'f1_score': {'High': 0.73, 'Low': 0.86, 'Medium': 0.67}
    }
    
    # Load confusion matrix and model comparison plots if they exist
    confusion_matrix_path = 'confusion_matrix.png'
    model_comparison_path = 'model_comparison.png'
    
    confusion_matrix_img = None
    model_comparison_img = None
    
    if os.path.exists(confusion_matrix_path):
        with open(confusion_matrix_path, 'rb') as f:
            confusion_matrix_img = base64.b64encode(f.read()).decode()
    
    if os.path.exists(model_comparison_path):
        with open(model_comparison_path, 'rb') as f:
            model_comparison_img = base64.b64encode(f.read()).decode()
    
    return render_template('metrics.html', 
                         metrics=metrics_data,
                         confusion_matrix=confusion_matrix_img,
                         model_comparison=model_comparison_img)

@app.route('/about')
def about():
    """About page with information about the application"""
    return render_template('about.html')

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Load model artifacts on startup
    if load_model_artifacts():
        logger.info("🚀 Starting Maternal Health Prediction App")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        logger.error("❌ Failed to load model artifacts. Please run the ML workflow first.")
        print("Please run 'python enhanced_ml_workflow.py' to train the model first.")
