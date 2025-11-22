import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
import matplotlib.pyplot as plt
import itertools
import pickle
import os
import dill
import joblib

# Load data
try:
    data_frames = [pd.read_csv(file) for file in ['C:/final project/pc1.csv', 'C:/final project/cm1.csv']]
    print("All data loaded successfully.")
    all_data = pd.concat(data_frames, ignore_index=True)
except FileNotFoundError as e:
    print(f"Error: {e}")
    all_data = None

# Preprocess data
if all_data is not None:
    all_data.fillna(all_data.mean(), inplace=True)
    X = all_data.drop(columns=['defects'])
    y = all_data['defects'].astype(int)  

    # Standardize data
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Split dataset into train and test 
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Define classifiers
    classifiers = [
        ('Random Forest', RandomForestClassifier(random_state=42)),
        ('Decision Tree', DecisionTreeClassifier(random_state=42)),
        ('AdaBoost', AdaBoostClassifier(random_state=42)),
        ('Naive Bayes', GaussianNB())
    ]

    # Handle class imbalance using SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # Handle class imbalance using RandomUnderSampler
    undersampler = RandomUnderSampler(random_state=42)
    X_train_undersampled, y_train_undersampled = undersampler.fit_resample(X_train, y_train)

    # Handle class imbalance using SMOTEENN
    smoteenn = SMOTEENN(random_state=42)
    X_train_smoteenn, y_train_smoteenn = smoteenn.fit_resample(X_train, y_train)

    trained_models = {}
    results = {}
    classifier_predictions = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42) 
    for clf_name, classifier in classifiers:
        results[clf_name] = {}
        classifier_predictions[clf_name] = {}
        
        # Using SMOTE
        cv_scores = cross_val_score(classifier, X_train_smote, y_train_smote, cv=kf, scoring='accuracy')
        mean_cv_accuracy = np.mean(cv_scores)
        classifier.fit(X_train_smote, y_train_smote)
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results[clf_name]['SMOTE'] = {'Accuracy': accuracy, 'Precision': precision, 'Recall': recall, 'F1-score': f1}
        classifier_predictions[clf_name]['SMOTE'] = y_pred

        # Using RandomUnderSampler
        cv_scores = cross_val_score(classifier, X_train_undersampled, y_train_undersampled, cv=kf, scoring='accuracy')
        mean_cv_accuracy = np.mean(cv_scores)
        classifier.fit(X_train_undersampled, y_train_undersampled)
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results[clf_name]['RandomUnderSampler'] = {'Accuracy': accuracy, 'Precision': precision, 'Recall': recall, 'F1-score': f1}
        classifier_predictions[clf_name]['RandomUnderSampler'] = y_pred

        # Using SMOTEENN
        cv_scores = cross_val_score(classifier, X_train_smoteenn, y_train_smoteenn, cv=kf, scoring='accuracy')
        mean_cv_accuracy = np.mean(cv_scores)
        classifier.fit(X_train_smoteenn, y_train_smoteenn)
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results[clf_name]['SMOTEENN'] = {'Accuracy': accuracy, 'Precision': precision, 'Recall': recall, 'F1-score': f1}
        classifier_predictions[clf_name]['SMOTEENN'] = y_pred
        trained_models[clf_name] = classifier

    # Save trained models to disk
    models_folder = 'models'
    if not os.path.exists(models_folder):
        os.makedirs(models_folder)
    
    for clf_name, model in trained_models.items():
        model_filename = os.path.join(models_folder, f'{clf_name}_model.joblib')
        joblib.dump(model, model_filename)

       
    

    # Applying hard voting
    voting_classifiers = [('Voting Classifier', VotingClassifier(estimators=classifiers, voting='hard'))]
    for clf_name, voting_clf in voting_classifiers:
        voting_clf.fit(X_train, y_train)
        y_pred_voting = voting_clf.predict(X_test)
        voting_accuracy = accuracy_score(y_test, y_pred_voting)
        voting_precision = precision_score(y_test, y_pred_voting)
        voting_recall = recall_score(y_test, y_pred_voting)
        voting_f1 = f1_score(y_test, y_pred_voting)
        results[clf_name] = {'Accuracy': voting_accuracy, 'Precision': voting_precision,
                              'Recall': voting_recall, 'F1-score': voting_f1}
        classifier_predictions[clf_name] = {'': y_pred_voting}

    print("Models saved successfully.")
    print("\nClassifier Predictions:")
    for clf_name, clf_pred in classifier_predictions.items():
        print(f"{clf_name}: {clf_pred}")
        print("Performance Comparison:")
        
    for clf_name, clf_result in results.items():
        print(f"\nClassifier: {clf_name}")
        if clf_name == 'Voting Classifier':
            tech_result = clf_result  
            print(f"\tAccuracy: {tech_result.get('Accuracy')}")
            print(f"\tPrecision: {tech_result.get('Precision')}")
            print(f"\tRecall: {tech_result.get('Recall')}")
            print(f"\tF1-score: {tech_result.get('F1-score')}")
        else:
            for tech_name, tech_result in clf_result.items():
                print(f"Technique: {tech_name}")
                print(f"\tAccuracy: {tech_result.get('Accuracy')}")
                print(f"\tPrecision: {tech_result.get('Precision')}")
                print(f"\tRecall: {tech_result.get('Recall')}")
                print(f"\tF1-score: {tech_result.get('F1-score')}")
                best_accuracy = 0
best_classifier = None
best_technique = None
for clf_name, clf_result in results.items():
    for tech_name, tech_result in clf_result.items():
        accuracy = tech_result['Accuracy']
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_classifier = clf_name
            best_technique = tech_name

    print("\nBest Combination:")
    print(f"Classifier: {best_classifier}, Technique: {best_technique}")

    for clf_name, clf_result in classifier_predictions.items():
        for tech_name, y_pred in clf_result.items():
            if isinstance(y_pred, np.ndarray):
                y_true = y_test
                # Confusion Matrix
                cm = confusion_matrix(y_true, y_pred)
                plt.figure(figsize=(8, 6))
                
                print("Defective:", cm[1, 1])  # True positives
                print("Non-Defective:", cm[0, 0])
                plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                plt.title(f'Confusion Matrix - {clf_name} ({tech_name})')
                plt.colorbar()
                classes = ['Non-Defective', 'Defective']
                tick_marks = np.arange(len(classes))
                plt.xticks(tick_marks, classes, rotation=45)
                plt.yticks(tick_marks, classes)
                thresh = cm.max() / 2.
                for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
                    plt.text(j, i, format(cm[i, j], 'd'),
                             horizontalalignment="center",
                             color="white" if cm[i, j] > thresh else "black")
                plt.tight_layout()
                plt.ylabel('True label')
                plt.xlabel('Predicted label')
                plt.show()
                
           
                

                # ROC Curve
                fpr, tpr, thresholds = roc_curve(y_true, y_pred)
                roc_auc = auc(fpr, tpr)
                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title(f'ROC Curve - {clf_name} ({tech_name})')
                plt.legend(loc="lower right")
                plt.show()
