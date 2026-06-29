import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

class MedicalClaimsPredictor:
    def __init__(self, data):
        self.data = data
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.X = None
        self.y = None
        self.X_train, self.X_test = None, None
        self.y_train, self.y_test = None, None

    def prepare_features(self):
        """Splits the preprocessed dataset into training and testing features."""
        # Drop the original 'charges' and target 'log_charges' from features
        target_col = 'log_charges' if 'log_charges' in self.data.columns else 'charges'
        
        self.y = self.data[target_col]
        
        # Select all columns except the target variables
        cols_to_drop = [c for c in ['charges', 'log_charges', 'children'] if c in self.data.columns]
        self.X = self.data.drop(columns=cols_to_drop)
        
        # Train-test split (using a small split size here since we are using dummy data)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.33, random_state=42
        )
        print(f"📐 Features Prepared. Training features shape: {self.X_train.shape}")

    def train_model(self):
        """Trains a Random Forest Regressor to estimate medical risk profiles."""
        if self.X_train is None:
            self.prepare_features()
            
        self.model.fit(self.X_train, self.y_train)
        print("🧠 Actuarial Pricing Model successfully trained.")

    def evaluate(self):
        """Evaluates model precision using R-squared and Root Mean Squared Error (RMSE)."""
        predictions = self.model.predict(self.X_test)
        
        # If we trained on log_charges, convert predictions back to original dollars ($)
        # using exponential function np.expm1()
        y_test_actual = np.expm1(self.y_test)
        predictions_actual = np.expm1(predictions)
        
        rmse = np.sqrt(mean_squared_error(y_test_actual, predictions_actual))
        r2 = r2_score(self.y_test, predictions)
        
        print("\n=== Model Performance Evaluation ===")
        print(f"📉 Root Mean Squared Error (RMSE): ${rmse:.2f}")
        print(f"📈 R-squared Score: {r2:.4f}")
        return r2, rmse

if __name__ == "__main__":
    # Test file execution by combining our pipeline script with the predictor
    import os
    from data_pipeline import MedicalDataPipeline
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CSV_PATH = os.path.join(BASE_DIR, "data", "insurance.csv")
    
    # Process the raw data
    pipeline = MedicalDataPipeline(CSV_PATH)
    processed_df = pipeline.preprocess()
    
    # Run predictions
    predictor = MedicalClaimsPredictor(processed_df)
    predictor.train_model()
    predictor.evaluate()