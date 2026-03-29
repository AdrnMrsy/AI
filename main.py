import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def engineer_features(data):
    """Parses composite strings and drops irrelevant columns as per Group 3 recommendations."""
    df = data.copy()
    
    # Drop the irrelevant 'Name' attribute to prevent overfitting [cite: 25]
    if 'Name' in df.columns:
        df = df.drop(columns=['Name'])
        
    # Extract GroupSize from PassengerId [cite: 25]
    if 'PassengerId' in df.columns:
        df['Group'] = df['PassengerId'].str.split('_').str[0]
        df['GroupSize'] = df.groupby('Group')['Group'].transform('count')
        df = df.drop(columns=['Group', 'PassengerId']) 
    
    # Parse and split the composite 'Cabin' feature into Deck, Number, and Side [cite: 25]
    if 'Cabin' in df.columns:
        df[['Cabin_Deck', 'Cabin_Num', 'Cabin_Side']] = df['Cabin'].str.split('/', expand=True)
        df['Cabin_Num'] = pd.to_numeric(df['Cabin_Num'], errors='coerce')
        df = df.drop(columns=['Cabin'])
        
    return df

def preprocess_data(X_train, X_test):
    """Applies imputation, binning, scaling, and encoding to train and test splits."""
    numeric_cols = ['Age', 'Cabin_Num', 'GroupSize']
    amenity_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck'] 
    categorical_cols = ['HomePlanet', 'Destination', 'Cabin_Deck', 'Cabin_Side']
    boolean_cols = ['CryoSleep', 'VIP']
    
    # 1. Impute missing numerical values using the median [cite: 25]
    num_imputer = SimpleImputer(strategy='median')
    X_train[numeric_cols + amenity_cols] = num_imputer.fit_transform(X_train[numeric_cols + amenity_cols])
    X_test[numeric_cols + amenity_cols] = num_imputer.transform(X_test[numeric_cols + amenity_cols])
    
    # 2. Impute missing categorical and boolean values with "Unknown" [cite: 25]
    cat_imputer = SimpleImputer(strategy='constant', fill_value='Unknown')
    X_train[categorical_cols + boolean_cols] = X_train[categorical_cols + boolean_cols].astype(str)
    X_test[categorical_cols + boolean_cols] = X_test[categorical_cols + boolean_cols].astype(str)
    X_train[categorical_cols + boolean_cols] = cat_imputer.fit_transform(X_train[categorical_cols + boolean_cols])
    X_test[categorical_cols + boolean_cols] = cat_imputer.transform(X_test[categorical_cols + boolean_cols])
    
    # 3. Handle Amenity Outliers via Equal-Frequency Binning [cite: 25]
    binner = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    X_train[amenity_cols] = binner.fit_transform(X_train[amenity_cols])
    X_test[amenity_cols] = binner.transform(X_test[amenity_cols])
    
    # 4. Feature Scaling (Standardization) [cite: 25]
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    # 5. One-Hot Encoding for categorical and boolean features [cite: 25]
    X_train = pd.get_dummies(X_train, columns=categorical_cols + boolean_cols, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=categorical_cols + boolean_cols, drop_first=True)
    
    # Align columns in case some categories were missing in the test split
    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)
    
    return X_train, X_test

def main():
    # 1. Load Data
    print("Loading dataset...")
    try:
        df = pd.read_csv('data/train.csv')
    except FileNotFoundError:
        print("Error: train.csv not found. Please ensure it is inside the 'data' folder.")
        return
    
    # 2. Engineer Features
    print("Engineering features...")
    df = engineer_features(df)
    
    # 3. Separate features and target
    X = df.drop(columns=['Transported'])
    y = df['Transported'].astype(int) 
    
    # 4. Train/Test Split (80/20)
    print("Splitting data (80% Training, 20% Testing)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Preprocess Data
    print("Applying preprocessing steps...")
    X_train, X_test = preprocess_data(X_train_raw, X_test_raw)
    
    # --- NEW: Save the Preprocessed Dataset ---
    print("Saving preprocessed datasets to 'output' folder...")
    os.makedirs('output', exist_ok=True)
    
    # Create copies and re-attach the target variable for saving
    train_saved = X_train.copy()
    train_saved['Transported'] = y_train.values
    test_saved = X_test.copy()
    test_saved['Transported'] = y_test.values
    
    # Save to CSV
    train_saved.to_csv('output/train_preprocessed.csv', index=False)
    test_saved.to_csv('output/test_preprocessed.csv', index=False)
    # ------------------------------------------

    # 6. Train the Model
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # 7. Evaluate Model
    y_pred = rf_model.predict(X_test)
    print("\n" + "="*30)
    print("--- MODEL EVALUATION ---")
    print("="*30)
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # 8. Feature Importance Visualization
    print("Generating Feature Importance Chart...")
    importances = rf_model.feature_importances_
    feature_names = X_train.columns
    feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_imp_df['Feature'][:10], feature_imp_df['Importance'][:10], color='skyblue')
    plt.xlabel('Relative Importance Score')
    plt.ylabel('Features')
    plt.title('Top 10 Most Predictive Features for Spaceship Titanic Transport')
    plt.gca().invert_yaxis()
    
    # Ensure output directory exists and save the plot
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/feature_importance.png')
    print("Visualization saved to 'output/feature_importance.png'.")
    plt.show()

if __name__ == "__main__":
    main()