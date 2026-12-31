# Insurance_Cost_Prediction_Linear_Regression_Model
Predicts individual medical insurance charges using Linear Regression. Includes exploratory data analysis (EDA), BMI feature engineering, statistical feature selection (Pearson correlation &amp; Chi-Square tests), and model evaluation achieving an R² score of 0.80.

Medical Insurance Cost Prediction

A machine learning project that analyzes personal demographic and health attributes to predict individual medical insurance charges using Linear Regression.

Overview

This project walks through an end-to-end data science workflow—from exploratory data analysis (EDA) and statistical feature selection to preprocessing and linear regression modeling—on the Medical Cost Personal Dataset (insurance.csv).

Dataset

The dataset contains 1,338 records (1,337 after removing duplicates) across 7 features:
• age: Age of the primary beneficiary
• sex: Insurance contractor gender (male, female)
• bmi: Body Mass Index
• children: Number of children/dependents covered by health insurance
• smoker: Smoking status (yes, no)
• region: Beneficiary's residential area in the US (northeast, northwest, southeast, southwest)
• charges: Individual medical costs billed by health insurance (Target Variable)

Key Workflow & Methodology


1. Exploratory Data Analysis (EDA)

• Inspected data distributions using histograms with KDE overlays, count plots, and box plots to identify skewness and outliers.
• Checked for missing values (none found) and analyzed feature correlations via a heatmap.

2. Data Cleaning & Preprocessing

• Deduplication: Removed 1 duplicate row, resulting in 1,337 clean entries.
• Binary Encoding: Mapped sex (is_female: 0/1) and smoker (is_smoker: 0/1) into binary numerical columns.
• Feature Engineering: Categorized continuous bmi values into standard weight classes (Underweight, Normal, Overweight, Obese) and applied One-Hot Encoding.
• Feature Scaling: Standardized numerical features (age, bmi, children) using StandardScaler.

3. Statistical Feature Selection

• Pearson Correlation: Measured linear relationships between features and charges, identifying is_smoker (r = 0.79), age (r = 0.30), and bmi_category_Obese (r = 0.20) as the strongest positive predictors.
• Chi-Square Test (α = 0.05): Tested categorical variables against binned charges quartiles, retaining statistically significant features (is_smoker, region_southeast, is_female, bmi_category_Obese) and dropping non-significant ones.

4. Model Training & Evaluation

• Split the final dataset into 80% training and 20% testing sets (random_state=42).
• Trained a Linear Regression model using scikit-learn.

Results

• R² Score: 0.8041
• Adjusted R² Score: 0.7988
The model explains roughly 80.4% of the variance in medical insurance charges on unseen test data.

Technologies Used

• Python 3
• Data Manipulation: pandas, numpy
• Data Visualization: matplotlib, seaborn
• Statistical Analysis & ML: scipy, scikit-learn

Getting Started


Prerequisites

Install the required dependencies:
bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
Use code with caution.

Running the Notebook

1. Clone this repository:bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
Use code with caution.
2. Ensure insurance.csv is in the root directory alongside the notebook.
3. Launch Jupyter Notebook or open the .ipynb file in Google Colab and run all cells.
