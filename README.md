# 📡 Telecom Customer Churn Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-streamlit-link-here.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

## 📝 Project Overview
Customer retention is one of the most critical factors in maintaining company revenue. This project is an end-to-end Machine Learning classification web application designed to predict whether a telecom customer is likely to leave (churn) or continue using the service. 

By analyzing behavioral and demographic metrics—such as tenure, monthly charges, contract type, and age—the system provides a proactive forecast of customer churn, allowing businesses to offer targeted retention strategies before losing the customer.

## ✨ Key Features
* **Predictive Analytics Engine:** Utilizes a Random Forest Classifier to calculate the exact probability of a customer churning.
* **Feature Engineering:** Includes custom engineered features such as "Average Monthly Spend" and "Contract Type Grouping" to maximize model accuracy.
* **Interactive EDA Dashboard:** Features a futuristic Streamlit interface with rich Plotly visualizations (Pie charts, overlay histograms, and correlation heatmaps).
* **Model Evaluation Metrics:** Dynamically displays Accuracy, Precision, Recall, F1 Score, and an interactive Confusion Matrix.
* **Real-time Inference:** Users can input customer details via sliders and dropdowns to trigger a live risk analysis.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** Scikit-Learn (`RandomForestClassifier`, `LogisticRegression`, `DecisionTreeClassifier`)
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Plotly (`plotly.express`, `plotly.graph_objects`)
* **Web Deployment:** Streamlit, Streamlit Community Cloud

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/churn-prediction-project.git](https://github.com/your-username/churn-prediction-project.git)
   cd churn-prediction-project
