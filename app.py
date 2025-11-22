from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import pandas as pd
import os
from git import Repo
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB  # Import Naive Bayes
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve,auc
import joblib
from flask_cors import CORS
import numpy as np
import traceback
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
from flask import session
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import math
import zipfile
from collections import defaultdict
from collections import Counter
from operator import itemgetter
import tarfile
import shutil
import subprocess
import json
import tempfile
import cloc
from radon.complexity import cc_visit
from radon.metrics import mi_visit
from radon.raw import analyze
import hashlib

from git import Repo, InvalidGitRepositoryError, NoSuchPathError

import radon.complexity
import matplotlib
matplotlib.use('Agg')


app = Flask(__name__)
CORS(app)


MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024 


models_folder = 'models'
clf_name = 'classifier_model'

UPLOAD_FOLDER = 'uploads'
EXTRACT_FOLDER = 'extracted'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['EXTRACT_FOLDER'] = EXTRACT_FOLDER


@app.route('/')
def index():
    return render_template('index.html')



@app.route('/upload_data', methods=['POST'])
def upload_file():
    try:
        print("Upload request received.")

        # Parse pagination parameters
        page = int(request.args.get('page', 1))
        page_size = int(request.args.get('page_size', 8))  # Default page size is 5

        if 'file' not in request.files:
            print("No file selected.")
            return jsonify({'error': 'No file selected.'}), 400

        file = request.files['file']
        if file.filename == '':
            print("No file selected.")
            return jsonify({'error': 'No file selected.'}), 400

        if file and file.filename.endswith('.csv'):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
            print("Saving file to:", file_path)
            file.save(file_path)
            print("File saved successfully.")

            # Read the uploaded CSV file and convert it to JSON format
            data = pd.read_csv(file_path)

            # Calculate total number of pages
            total_pages = math.ceil(len(data) / page_size)

            # Calculate start and end indices for pagination
            start_index = (page - 1) * page_size
            end_index = min(start_index + page_size, len(data))

            # Extract the subset of data for the requested page
            paginated_data = data.iloc[start_index:end_index].to_dict(orient='records')

            return jsonify({
                'message': 'File uploaded successfully.',
                'filename': file.filename,
                'total_pages': total_pages,
                'current_page': page,
                'data': paginated_data
            }), 200
        else:
            print("Invalid file format.")
            return jsonify({'error': 'Invalid file format. Please upload a CSV file.'}), 400
    except Exception as e:
        print("Error:", e)
        return jsonify({'error': f'Error occurred while uploading file: {e}'}), 500

@app.route('/train_model', methods=['POST'])
def train_model():
    try:
        if 'filename' not in request.json or 'classifiers' not in request.json or 'techniques' not in request.json:
            return jsonify({'success': False, 'message': 'Missing required fields in request.'}), 400

        filename = request.json['filename']
        all_data = pd.read_csv(filename)

        X = all_data.drop(columns=['defects'])
        y = all_data['defects'].astype(int)
        
        # Check if the percentage of training data is specified
        if 'train_size' in request.json:
            train_size = float(request.json['train_size'])
            if train_size <= 0 or train_size >= 1:
                return jsonify({'success': False, 'message': 'Invalid train_size. Please provide a value between 0 and 1.'}), 400
            X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(X, y, np.arange(len(y)), train_size=train_size, random_state=42)
        else:
            # Use default train-test split
            X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(X, y, np.arange(len(y)), test_size=0.2, random_state=42)

        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        selected_classifiers = request.json['classifiers']
        selected_techniques = request.json['techniques']

        results = defaultdict(dict)
        best_metrics = {
            'accuracy': 0,
            'precision': 0,
            'recall': 0,
            'f1': 0
        }
        best_classifier = ''
        best_technique = ''

        for classifier_name in selected_classifiers:
            for technique_name in selected_techniques:
                if classifier_name == 'Random Forest':
                    classifier = RandomForestClassifier(random_state=42)
                elif classifier_name == 'Decision Tree':
                    classifier = DecisionTreeClassifier(random_state=42)
                elif classifier_name == 'AdaBoost':
                    classifier = AdaBoostClassifier(random_state=42)
                elif classifier_name == 'Naive Bayes':
                    classifier = GaussianNB()

                if technique_name == 'SMOTE':
                    X_resampled, y_resampled = SMOTE().fit_resample(X_train_scaled, y_train)
                elif technique_name == 'RandomUnderSampler':
                    X_resampled, y_resampled = RandomUnderSampler().fit_resample(X_train_scaled, y_train)
                elif technique_name == 'SMOTEENN':
                    X_resampled, y_resampled = SMOTEENN().fit_resample(X_train_scaled, y_train)

                classifier.fit(X_resampled, y_resampled)
                y_pred = classifier.predict(X_test_scaled)

                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)

                metrics = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }

                if f1 > best_metrics['f1']:
                    best_metrics = metrics
                    best_classifier = classifier_name
                    best_technique = technique_name

                results[classifier_name + " - " + technique_name]['metrics'] = metrics

                joblib.dump(classifier, f'{classifier_name}_{technique_name}_model.pkl')

                create_histograms(metrics, classifier_name, technique_name)

        # Save the train and test indices
        indices = {
            'train_indices': train_indices.tolist(),
            'test_indices': test_indices.tolist()
        }
        with open('train_test_indices.json', 'w') as f:
            json.dump(indices, f)

        logging.info('Models trained and saved successfully.')
        return jsonify({
            'success': True,
            'message': 'Models trained and saved successfully.',
            'results': dict(results),
            'best_classifier': best_classifier,
            'best_technique': best_technique,
            'best_metrics': best_metrics
        })

    except Exception as e:
        logging.error(f'Error occurred: {e}')
        return jsonify({'success': False, 'message': f'Error: {e}'}), 500




def create_histograms(metrics, classifier_name, technique_name):
    plt.figure(figsize=(12, 8))

    # Create histograms for each metric
    for i, (metric_name, metric_value) in enumerate(metrics.items()):
        plt.subplot(2, 2, i+1)
        plt.hist(metric_value, bins=10, color='skyblue', edgecolor='black')
        plt.title(f'{classifier_name} - {technique_name} - {metric_name}')
        plt.xlabel(metric_name)
        plt.ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(f'{classifier_name}_{technique_name}_histograms.png')
    plt.close()

def remove_infinity_from_thresholds(thresholds, fpr, tpr):  
    new_thresholds = []
    new_fpr = []
    new_tpr = []

    for i, threshold in enumerate(thresholds):
        if not np.isinf(threshold):
            new_thresholds.append(threshold)
            new_fpr.append(fpr[i])
            new_tpr.append(tpr[i])

    return new_thresholds, new_fpr, new_tpr
@app.route('/test_instance', methods=['POST'])
def test_instance():
    try:
       
        data = request.json

       
        if 'filename' not in data:
            return jsonify({'error': 'Missing filename in the request data.'}), 400

        filename = data['filename']

        # Load the dataset
        all_data = pd.read_csv(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        
        # Split the data into features (X) and labels (y)
        X = all_data.drop(columns=['defects'])  # Adjust column name as per your dataset
        y_true = all_data['defects'].values  
        X_test, y_test = X, y_true  # Assuming the entire dataset is for testing

        # Handle NaNs in y_test and X_test
        nan_indices = np.isnan(y_test.astype(float))  # Ensure y_test is of float data type
        y_test = y_test[~nan_indices]
        X_test = X_test[~nan_indices]

        # Convert labels to integers
        y_test = y_test.astype(int)

        # Load the trained models and make predictions
        results = {}
        selected_classifiers = request.json.get('classifiers', [])
        selected_techniques = request.json.get('techniques', [])
        for classifier_name in selected_classifiers:
            for technique_name in selected_techniques:
                # Load the trained model
                model_path = f'{classifier_name}_{technique_name}_model.pkl'
                if not os.path.exists(model_path):
                    continue  # Skip if model file not found

                classifier = joblib.load(model_path)

                # Make predictions on the test data
                y_pred = classifier.predict(X_test)

                # Convert predictions to integers
                y_pred = y_pred.astype(int)

                # Compute ROC curve and ROC area
                fpr, tpr, _ = roc_curve(y_test, y_pred)

                # Compute ROC area under the curve
                roc_auc = auc(fpr, tpr)

                # Store predictions and ROC curve data in results dictionary
                results[f"{classifier_name} - {technique_name}"] = {
                    'predictions': y_pred.tolist(),
                    'roc_curve': {
                        'fpr': fpr.tolist(),
                        'tpr': tpr.tolist(),
                        'roc_auc': roc_auc
                    }
                }

                # Create ROC curve figure
                create_roc_curve_figure(fpr, tpr, roc_auc, f'{classifier_name}_{technique_name}')

        return jsonify({'results': results}), 200

    except Exception as e:
        traceback.print_exc()  # Print traceback of the exception
        return jsonify({'error': f'Error occurred: {e}'}), 500

    


def create_roc_curve_figure(fpr, tpr, roc_auc, title):
    # Create a figure for the ROC curve
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.savefig(f'static/{title}_roc_curve.png')  
    plt.close() 







if __name__ == '__main__':
    app.run(debug=True)
