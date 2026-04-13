# 🚢 Titanic Survival Prediction

## 📌 Project Overview

This project applies **data analysis and machine learning techniques** to the Titanic dataset to predict passenger survival. It demonstrates a complete data science workflow including data preprocessing, exploratory data analysis (EDA), and predictive modeling.

---

## 🎯 Objective

To build a classification model that predicts whether a passenger survived based on features such as age, gender, passenger class, and fare.

---

## 📂 Dataset Source

The dataset used in this project is the **Titanic dataset**, a well-known dataset for beginner machine learning projects, available on Kaggle.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## 📊 Workflow

### 1. Data Cleaning

* Handled missing values:

  * Filled `Age` using median
  * Filled `Embarked` using mode
* Removed irrelevant columns:

  * `Cabin`, `Name`, `Ticket`, `PassengerId`

### 2. Feature Engineering

* Converted `Sex` into numerical format (0 = Male, 1 = Female)
* Applied One-Hot Encoding to `Embarked`

### 3. Exploratory Data Analysis (EDA)

* Analyzed survival distribution
* Compared survival rates by gender and passenger class
* Studied patterns in age and fare

### 4. Model Building

* Used Logistic Regression
* Split dataset into training and testing sets (80/20)
* Trained model and evaluated performance

---

## 📈 Model Performance

* **Accuracy:** 81%

The model performs well and captures key survival patterns effectively.

---

## 🔍 Key Insights

* Female passengers had significantly higher survival rates
* First-class passengers had better survival chances
* Higher ticket fare is associated with increased survival probability
* Age and family-related features also influence survival

---

## 📊 Sample Visualizations

* Survival Count Distribution
* Survival by Gender
* Survival by Passenger Class

*(Visualizations generated using Matplotlib and Seaborn)*

---

## 📂 Project Structure

```
Titanic-Survival-Project/
│
├── titanic_dataset.csv
├── cleaned_titanic.csv
├── titanic_analysis.py
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Run the project:

```
python titanic_analysis.py
```

---

## 🌟 Future Improvements

* Implement advanced models (Random Forest, XGBoost)
* Perform hyperparameter tuning
* Build an interactive web application using Streamlit
* Add more feature engineering techniques

---

## 📌 Conclusion

This project demonstrates how data preprocessing, visualization, and machine learning can be combined to build an effective predictive model for real-world datasets.

---

## 👩‍💻 Author

**Nalagarla Ramyasri**

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!
