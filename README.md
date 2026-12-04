CreditLens — Explainable Credit Risk Intelligence

An end-to-end machine learning and explainable AI system for predicting credit card default risk using financial and repayment history.

Developed as part of the Introduction to Machine Learning course at the Institute of Business Administration (IBA), Karachi.
Project Overview
CreditLens combines machine learning with explainable artificial intelligence to provide credit default predictions and transparent, instance-level explanations using LIME and SHAP.
Dataset
- Source: UCI Default of Credit Card Clients Dataset
- Total observations: 30,000
- Financial input features: 19
- Training observations: 23,955
- Testing observations: 6,045
- Target: Credit card default
Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
Machine Learning Models
Model	Test ROC-AUC	Accuracy
Logistic Regression	0.7356	67.91%
Random Forest	0.7800	81.82%
XGBoost	0.7821	82.05%
LightGBM	0.7818	82.15%

XGBoost was selected based on cross-validation ROC-AUC.
Explainable AI
The system implements:
- Local Interpretable Model-Agnostic Explanations (LIME)
- Permutation SHAP
- Weighted local fidelity (R²)
- Surrogate prediction error
- SHAP reconstruction error
- Top-3 feature agreement
- Directional agreement
- Five-seed LIME stability analysis
Experimental Results
Metric	Result
Held-out observations evaluated	50
Mean LIME fidelity R²	0.1807
Mean LIME prediction error	0.0577
Mean SHAP reconstruction error	2.55 × 10⁻⁹
Mean top-3 agreement	71.33%
Directional agreement	100%
SHAP reconstruction checks passed	50/50

The experiments demonstrate that explanation stability and feature agreement do not necessarily guarantee high local fidelity.
Technology Stack
Python, Scikit-learn, XGBoost, LightGBM, LIME, SHAP, Streamlit, Plotly, Pandas, NumPy, Matplotlib and Seaborn.
Installation
Clone the repository and create a Python 3.10 virtual environment.

Install the required dependencies:

pip install -r requirements.txt

Launch the application:

streamlit run app.py
Reproducing the Experiments
Execute the following scripts in order:
1. python download_data.py
2. python src/preprocessing.py
3. python src/eda.py
4. python src/train.py
5. python src/explainability.py
6. python src/evaluate_explanations.py
The trained model and explainer artifacts are included in the repository. Retraining is not required to launch the application.
Application Features
- Interactive credit default prediction
- Financial input validation
- LIME and SHAP visualizations
- Explanation reliability diagnostics
- Model performance comparison
- Representative explanation case studies
- Random seed stability analysis
Limitations
The dataset represents historical Taiwanese credit card customers and may not generalize to other populations or current financial conditions. LIME demonstrated low local fidelity for many evaluated observations. SHAP contributions are approximate and describe model behavior rather than causal relationships.
Disclaimer
CreditLens is an educational research prototype and must not be used for real-world lending or credit approval decisions.