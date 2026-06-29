import numpy as np
import pandas as pd

class ActuarialLossReserver:
    def __init__(self, cumulative_triangle: pd.DataFrame):
        """
        Expects a pandas DataFrame acting as a cumulative loss triangle.
        Rows = Accident Years, Columns = Development Years (1, 2, 3...)
        """
        self.triangle = cumulative_triangle.copy()
        self.development_factors = []
        self.cdf = [] # Cumulative Development Factors
        self.ultimate_losses = None
        self.ibnr_reserves = None

    def calculate_development_factors(self):
        """Calculates Age-to-Age link ratios (Development Factors)."""
        num_years = self.triangle.shape[1]
        factors = []
        
        for j in range(num_years - 1):
            # Sum of claims in development year j+1 for all available accident years
            numerator = self.triangle.iloc[:(num_years - 1 - j), j + 1].sum()
            # Sum of claims in development year j for the same accident years
            denominator = self.triangle.iloc[:(num_years - 1 - j), j].sum()
            
            ldf = numerator / denominator if denominator != 0 else 1.0
            factors.append(ldf)
            
        self.development_factors = factors
        print(f"📈 Age-to-Age Development Factors (LDF): {[round(f, 3) for f in self.development_factors]}")
        return self.development_factors

    def project_ultimate_losses(self):
        """Calculates Cumulative Development Factors (CDF) and squints into the future to project ultimate claims."""
        if not self.development_factors:
            self.calculate_development_factors()
            
        num_years = self.triangle.shape[1]
        
        # Calculate CDF by working backwards from the oldest development year
        cdf = [1.0]
        for f in reversed(self.development_factors):
            cdf.insert(0, cdf[0] * f)
        self.cdf = cdf
        
        # Project Ultimate Losses for each accident year
        ultimate_losses = []
        latest_diagonal = []
        
        for i in range(num_years):
            # Get the latest known cumulative paid claim value (the diagonal element)
            latest_val = self.triangle.iloc[i, num_years - 1 - i]
            latest_diagonal.append(latest_val)
            
            # Ultimate Loss = Latest Paid * CDF for that development step
            year_cdf = self.cdf[num_years - 1 - i]
            ultimate_losses.append(latest_val * year_cdf)
            
        self.ultimate_losses = pd.Series(ultimate_losses, index=self.triangle.index)
        latest_paid = pd.Series(latest_diagonal, index=self.triangle.index)
        
        # IBNR Reserves = Projected Ultimate Losses - Current Paid Losses
        self.ibnr_reserves = self.ultimate_losses - latest_paid
        
        print("🔮 Actuarial Ultimate Loss projections and IBNR calculations complete.")
        return self.ibnr_reserves

if __name__ == "__main__":
    print("📐 Testing Actuarial Loss Reserver with an industry sample Loss Triangle...")
    
    # Standard historical health claims aggregate data (Accident Years 2023-2025 vs Dev Years 12-36 Months)
    sample_triangle_data = {
        12: [500000, 650000, 720000],  # Dev Year 1
        24: [800000, 980000, np.nan],  # Dev Year 2 (2025 is missing/developing)
        36: [1000000, np.nan, np.nan]  # Dev Year 3 (2024 & 2025 are missing/developing)
    }
    
    historical_triangle = pd.DataFrame(sample_triangle_data, index=["AY_2023", "AY_2024", "AY_2025"])
    print("\n--- Input Cumulative Loss Triangle ---")
    print(historical_triangle)
    print("--------------------------------------\n")
    
    reserver = ActuarialLossReserver(historical_triangle)
    reserver.calculate_development_factors()
    ibnr = reserver.project_ultimate_losses()
    
    print("\n=== Calculated Outstanding IBNR Reserves ===")
    for year, amt in ibnr.items():
        print(f"📅 {year}: ${amt:,.2f}")