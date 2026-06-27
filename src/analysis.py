import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configurations
DATA_PATH = "../insurance.csv"
IMAGES_DIR = "../images"
MODELS_DIR = "../models"
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

findings = {}

def main():
    print("1. Loading Data...")
    df = pd.read_csv(DATA_PATH)
    
    print("2. Exploratory Data Analysis (EDA)...")
    
    # Structural Analysis
    findings['shape'] = df.shape
    findings['columns'] = list(df.columns)
    findings['missing_values'] = df.isnull().sum().to_dict()
    findings['data_types'] = df.dtypes.astype(str).to_dict()
    
    # Descriptive Statistics
    desc_stats = df.describe().to_dict()
    findings['desc_stats'] = desc_stats
    
    # Visualizations
    plt_sns.set_theme(style="whitegrid")
    
    # A. Target variable distribution (Charges)
    plt.figure(figsize=(8, 5))
    plt_sns.histplot(df['charges'], kde=True, color='blue', bins=30)
    plt.title("Distribusi Biaya Asuransi (Charges)")
    plt.savefig(os.path.join(IMAGES_DIR, 'charges_distribution.png'))
    plt.close()
    
    # B. Smoker vs Charges
    plt.figure(figsize=(6, 5))
    plt_sns.boxplot(x='smoker', y='charges', data=df, hue='smoker', legend=False, palette='Set2')
    plt.title("Biaya Asuransi Berdasarkan Status Perokok")
    plt.savefig(os.path.join(IMAGES_DIR, 'smoker_vs_charges.png'))
    plt.close()
    
    # C. BMI vs Charges (Scatter)
    plt.figure(figsize=(8, 5))
    plt_sns.scatterplot(x='bmi', y='charges', hue='smoker', data=df, palette='Set1', alpha=0.7)
    plt.title("BMI vs Biaya Asuransi (Berdasarkan Status Perokok)")
    plt.savefig(os.path.join(IMAGES_DIR, 'bmi_vs_charges.png'))
    plt.close()

    # D. Correlation Heatmap (only numeric columns)
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    plt_sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Heatmap Korelasi")
    plt.savefig(os.path.join(IMAGES_DIR, 'correlation_heatmap.png'))
    plt.close()

    print("3. Data Pre-processing...")
    
    # Encoding categorical data
    # One-Hot Encoding for 'sex', 'smoker', 'region'
    df_cleaned = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    
    # Separating features and target
    X = df_cleaned.drop('charges', axis=1)
    y = df_cleaned['charges']
    
    # Splitting dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler and column names
    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    
    with open(os.path.join(MODELS_DIR, 'columns.pkl'), 'wb') as f:
        pickle.dump(list(X.columns), f)
        
    print("4. Model Training...")
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    
    # Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    
    print("5. Model Evaluation...")
    def evaluate(y_true, y_pred, model_name):
        metrics = {
            'MAE': float(mean_absolute_error(y_true, y_pred)),
            'MSE': float(mean_squared_error(y_true, y_pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'R2 Score': float(r2_score(y_true, y_pred))
        }
        
        # Actual vs Predicted plot
        plt.figure(figsize=(6, 5))
        plt.scatter(y_true, y_pred, alpha=0.5, color='green')
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Charges')
        plt.ylabel('Predicted Charges')
        plt.title(f'Actual vs Predicted: {model_name}')
        plt.savefig(os.path.join(IMAGES_DIR, f'actual_vs_pred_{model_name.lower().replace(" ", "_")}.png'))
        plt.close()
        
        return metrics

    findings['metrics_lr'] = evaluate(y_test, lr_pred, "Linear Regression")
    findings['metrics_rf'] = evaluate(y_test, rf_pred, "Random Forest")
    
    print("Linear Regression Metrics:", findings['metrics_lr'])
    print("Random Forest Metrics:", findings['metrics_rf'])
    
    # Determine the best model (Highest R2 Score)
    if findings['metrics_lr']['R2 Score'] > findings['metrics_rf']['R2 Score']:
        best_model = lr
        best_name = "Linear Regression"
    else:
        best_model = rf
        best_name = "Random Forest"
        
    print(f"Best Model is {best_name}")
    
    # Save the best model
    with open(os.path.join(MODELS_DIR, 'best_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    
    with open(os.path.join(MODELS_DIR, 'findings.json'), 'w') as f:
        json.dump(findings, f, default=str)
        
    print("All tasks completed successfully!")

if __name__ == "__main__":
    main()
