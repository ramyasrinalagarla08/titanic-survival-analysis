# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic_dataset.csv")

# -------------------------------
# DATA CLEANING
# -------------------------------

# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill missing Embarked with mode
if 'Embarked' in df.columns:
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Convert Sex to numeric
df['Sex'] = df['Sex'].str.lower().str.strip()
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Convert Embarked using one-hot encoding (if exists)
if 'Embarked' in df.columns:
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Drop unnecessary columns safely
cols_to_drop = ['Cabin', 'Name', 'Ticket', 'PassengerId']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

df.to_csv("cleaned_titanic.csv", index=False)

# -------------------------------
# EDA (GRAPHS)
# -------------------------------

# Survival count
df['Survived'].value_counts().plot(kind='bar')
plt.title("Survival Count")
plt.show()

# Survival by gender
sns.barplot(x='Sex', y='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

# Survival by class
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title("Survival by Class")
plt.show()

# -------------------------------
# MACHINE LEARNING
# -------------------------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Split data
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)