import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle

print("Step 1: Data Collection (Generating synthetic telecom data)...")
np.random.seed(42)
n_customers = 1000

# Generating raw data
customer_id = [f"CUST_{i:04d}" for i in range(n_customers)]
gender = np.random.choice(['Male', 'Female'], n_customers)
age = np.random.randint(18, 80, n_customers)
contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_customers, p=[0.5, 0.3, 0.2])
tenure = np.random.randint(1, 73, n_customers) # Months
monthly_charges = np.random.uniform(20.0, 120.0, n_customers)
total_charges = tenure * monthly_charges + np.random.normal(0, 50, n_customers)

# Simulating churn logic (higher churn for month-to-month, high charges, low tenure)
churn_prob = np.zeros(n_customers)
churn_prob += np.where(contract == 'Month-to-month', 0.3, 0.0)
churn_prob += np.where(tenure < 12, 0.3, -0.1)
churn_prob += np.where(monthly_charges > 80, 0.2, 0.0)
churn_prob = np.clip(churn_prob, 0, 1)
churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    'Customer_ID': customer_id,
    'Gender': gender,
    'Age': age,
    'Contract': contract,
    'Tenure': tenure,
    'Monthly_Charges': monthly_charges,
    'Total_Charges': total_charges,
    'Churn': churn
})

# Injecting missing values to fulfill preprocessing requirements
df.loc[10, 'Total_Charges'] = np.nan
df.to_csv('raw_churn_data.csv', index=False)

print("Step 2 & 4: Data Preprocessing & Feature Engineering...")
df = pd.read_csv('raw_churn_data.csv')

# Handle missing values
df = df.dropna()

# Feature Engineering: Create Average Monthly Spend
df['Avg_Monthly_Spend'] = df['Total_Charges'] / df['Tenure']

# Feature Engineering: Contract type grouping
df['Is_Long_Term'] = df['Contract'].apply(lambda x: 1 if x in ['One year', 'Two year'] else 0)

# Feature Engineering: Remove irrelevant columns (Customer ID)
df_clean = df.drop(columns=['Customer_ID'])

# Encode categorical variables
le_gender = LabelEncoder()
df_clean['Gender_Encoded'] = le_gender.fit_transform(df_clean['Gender'])

le_contract = LabelEncoder()
df_clean['Contract_Encoded'] = le_contract.fit_transform(df_clean['Contract'])

# Define Features and Target
X = df_clean[['Age', 'Gender_Encoded', 'Contract_Encoded', 'Tenure', 'Monthly_Charges', 'Total_Charges', 'Avg_Monthly_Spend', 'Is_Long_Term']]
y = df_clean['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

df.to_csv('cleaned_churn_data.csv', index=False)

print("Step 5 & 6: Model Building & Evaluation...")
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6)
}

best_model = None

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n--- {name} ---")
    print(f"Accuracy:  {acc:.4f}\nPrecision: {prec:.4f}\nRecall:    {rec:.4f}\nF1 Score:  {f1:.4f}")
    
    if name == "Random Forest":
        best_model = model
        # Save confusion matrix data
        cm = confusion_matrix(y_test, y_pred)
        np.save('confusion_matrix.npy', cm)

print("\nSaving the recommended Random Forest Classifier...")
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('churn_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('encoders.pkl', 'wb') as f:
    pickle.dump({'gender': le_gender, 'contract': le_contract}, f)
print("Pipeline Execution Complete. Ready for app.py.")