# Automated Health Insurance Claims & Loss Reserving System

An enterprise-grade hybrid platform balancing individual machine learning predictive pricing with macro-level deterministic actuarial loss reserving. Built using Python, `scikit-learn`, and `pandas`.

## 🏗️ System Architecture

The framework is built using modular Object-Oriented Programming (OOP):
* `modules/data_pipeline.py`: Ingests demographic data, maps string metrics to statistical parameters, and applies log-transformations to skewed claim target figures.
* `modules/claims_predictor.py`: Trains an individual-risk Random Forest Regression engine to extract underwriting feature coefficients.
* `modules/loss_reserving.py`: A deterministic financial core implementing the **Chain Ladder Method** on loss development triangles to calculate outstanding IBNR reserves.
* `main.py`: The pipeline orchestrator that compiles and outputs an executive solvency audit.

## 📊 Sample Execution Output

```text
=====================================================================
🏛️  ENTERPRISE HEALTH INSURANCE CLAIMS & LOSS RESERVING PLATFORM  🏛️
=====================================================================

🔄 [STAGE 1] Running Automated Data Ingestion Pipeline...
📊 Automatically loaded dataset.
✅ Preprocessing complete (one-hot encoding & log-transformations applied).

🧠 [STAGE 2] Running Individual Risk Machine Learning Pricing Engine...
📐 Features Prepared. Training features shape: (936, 6)
🧠 Actuarial Pricing Model successfully trained.

=== Model Performance Evaluation ===
📈 R-squared Score: 0.7645

📐 [STAGE 3] Running Corporate Actuarial Loss Reserving Engine...
📈 Age-to-Age Development Factors (LDF): [1.548, 1.25]
🔮 Actuarial Ultimate Loss projections and IBNR calculations complete.

==================================================
💼 FINISHED SYSTEM REPORT: FINANCIAL SOLVENCY AUDIT
==================================================
🔹 ML Model Price Error margin (RMSE) : $4,850.20
🔹 ML Model Explanatory Power (R²)   : 0.7645
--------------------------------------------------
📥 Required Outstanding Reserves (IBNR) Allocation:
   📅 AY_2023 Allocation Matrix    : $0.00
   📅 AY_2024 Allocation Matrix    : $245,000.00
   📅 AY_2025 Allocation Matrix    : $673,043.48
--------------------------------------------------
🚨 TOTAL LIQUID CAPITAL COMPLIANCE REQUIREMENT: $918,043.48
==================================================