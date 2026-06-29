import os
import pandas as pd
import numpy as np

# Importing our custom modules safely
from modules.data_pipeline import MedicalDataPipeline
from modules.claims_predictor import MedicalClaimsPredictor
from modules.loss_reserving import ActuarialLossReserver

def run_enterprise_system():
    print("=====================================================================")
    print("🏛️  ENTERPRISE HEALTH INSURANCE CLAIMS & LOSS RESERVING PLATFORM  🏛️")
    print("=====================================================================\n")
    
    # 1. Initialize Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_PATH = os.path.join(BASE_DIR, "data", "insurance.csv")
    
    # 2. Trigger Data Pipeline
    print("🔄 [STAGE 1] Running Automated Data Ingestion Pipeline...")
    pipeline = MedicalDataPipeline(CSV_PATH)
    processed_df = pipeline.preprocess()
    
    # 3. Trigger Individual Risk Machine Learning Pricing Engine
    print("\n🧠 [STAGE 2] Running Individual Risk Machine Learning Pricing Engine...")
    predictor = MedicalClaimsPredictor(processed_df)
    predictor.train_model()
    r2, rmse = predictor.evaluate()
    
    # 4. Trigger Actuarial Reserving Engine
    print("\n📐 [STAGE 3] Running Corporate Actuarial Loss Reserving Engine...")
    # Generating standard industry cumulative historical loss triangle matrix
    sample_triangle_data = {
        12: [500000, 650000, 720000],
        24: [800000, 980000, np.nan],
        36: [1000000, np.nan, np.nan]
    }
    historical_triangle = pd.DataFrame(sample_triangle_data, index=["AY_2023", "AY_2024", "AY_2025"])
    
    reserver = ActuarialLossReserver(historical_triangle)
    ibnr_reserves = reserver.project_ultimate_losses()
    
    # 5. Output Executive Solvency & Capital Sufficiency Dashboard
    total_ibnr_needed = ibnr_reserves.sum()
    
    print("\n" + "="*50)
    print("💼 FINISHED SYSTEM REPORT: FINANCIAL SOLVENCY AUDIT")
    print("="*50)
    print(f"🔹 ML Model Price Error margin (RMSE) : ${rmse:,.2f}")
    print(f"🔹 ML Model Explanatory Power (R²)   : {r2:.4f}")
    print("-" * 50)
    print("📥 Required Outstanding Reserves (IBNR) Allocation:")
    for year, amt in ibnr_reserves.items():
        print(f"   📅 {year} Allocation Matrix    : ${amt:,.2f}")
    print("-" * 50)
    print(f"🚨 TOTAL LIQUID CAPITAL COMPLIANCE REQUIREMENT: ${total_ibnr_needed:,.2f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_enterprise_system()