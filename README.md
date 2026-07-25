# EcoType - Forest Cover Type Prediction

Predicts forest cover type (7 classes) from cartographic features using machine learning.

## Problem Statement
Classify forest cover type based on cartographic variables like elevation, slope, soil type, and wilderness area.

## Dataset
145,890 rows, 13 features (Elevation, Aspect, Slope, Soil Type, Wilderness Area, etc.)

## Workflow
- Data cleaning: outlier capping (IQR), skewness correction
- Encoding: One-Hot Encoding for Wilderness_Area and Soil_Type
- Class imbalance handled using SMOTE (applied on training data only)
- Feature selection: top 24 features via Random Forest importance (~95% cumulative importance)
- Trained & compared 5 models: Logistic Regression, Decision Tree, Random Forest, KNN, XGBoost
- Tuned Random Forest using RandomizedSearchCV

## Model Comparison
| Model | Accuracy |
|---|---|
| Logistic Regression | 50.6% |
| Decision Tree | 93.9% |
| **Random Forest (tuned)** | **95.7%** |
| KNN | 95.1% |
| XGBoost | 91.9% |

## Tech Stack
Python, pandas, scikit-learn, imbalanced-learn, XGBoost, Streamlit

## How to Run
\`\`\`
pip install -r requirements.txt
streamlit run app.py
\`\`\`

## Note on Model File
Due to GitHub's 100MB file size limit, the trained model (`best_model.pkl`, ~1.2GB) is not included in this repository. Run the notebook (`notebooks/01_data_understanding.ipynb`) to regenerate it locally before running the Streamlit app.