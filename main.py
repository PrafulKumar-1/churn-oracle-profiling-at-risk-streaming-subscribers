import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Generate synthetic data
data = {
    'CustomerID': range(100),
    'Age': np.random.randint(18, 70, 100),
    'Gender': np.random.choice(['Male', 'Female'], 100),
    'SubscriptionLengthMonths': np.random.randint(1, 24, 100),
    'MonthlyBill': np.random.uniform(20, 100, 100),
    'TotalViewingHours': np.random.randint(10, 200, 100),
    'AvgRating': np.random.uniform(1, 5, 100),
    'Churn': np.random.choice([0, 1], 100, p=[0.8, 0.2])  # 0: No Churn, 1: Churn
}

df = pd.DataFrame(data)

# Preprocessing
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Features and target
X = df[['Age', 'Gender', 'SubscriptionLengthMonths', 'MonthlyBill', 'TotalViewingHours', 'AvgRating']]
y = df['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model training (Random Forest)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
print("\nFeature Importances:\n", feature_importances)

# Visualization (Example: Feature Importance)
plt.figure(figsize=(10, 6))
feature_importances.sort_values().plot(kind='barh')
plt.title('Feature Importances')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()

# Visualization (Example: Churn Distribution)
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()