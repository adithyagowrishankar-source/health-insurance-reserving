import pandas as pd
import numpy as np

class MedicalDataPipeline:
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_data = None
        self.processed_data = None
        
    def load_data(self):
        """Loads the raw CSV dataset from the data folder."""
        try:
            self.raw_data = pd.read_csv(self.file_path)
            print(f"📊 Successfully loaded data. Shape: {self.raw_data.shape}")
            return self.raw_data
        except FileNotFoundError:
            print(f"❌ Error: File not found at {self.file_path}")
            raise

    def preprocess(self):
        """Preprocesses the medical cost data for Actuarial and ML processing."""
        if self.raw_data is None:
            self.load_data()
            
        df = self.raw_data.copy()
        
        # 1. Convert binary categorical variables to 0 and 1
        df['is_smoker'] = df['smoker'].apply(lambda x: 1 if x == 'yes' else 0)
        df['is_female'] = df['sex'].apply(lambda x: 1 if x == 'female' else 0)
        
        # 2. One-hot encode the region category
        df = pd.get_dummies(df, columns=['region'], drop_first=True, dtype=int)
        
        # 3. Actuarial transformation: Log-transform the skewed 'charges' column
        # Most medical claims are small, but a few are huge. Log helps linear models.
        df['log_charges'] = np.log1p(df['charges'])
        
        # Clean up columns no longer needed in their raw form
        df = df.drop(columns=['sex', 'smoker'])
        
        self.processed_data = df
        print("✅ Preprocessing complete (one-hot encoding & log-transformations applied).")
        return self.processed_data

# Quick test logic to ensure it runs standalone
if __name__ == "__main__":
    # If running this file directly, check if it works
    pipeline = MedicalDataPipeline("data/insurance.csv")
    processed_df = pipeline.preprocess()
    print(processed_df.head())