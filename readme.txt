House Price Prediction using Machine Learning

 Overview

This project builds a machine learning model to predict house prices using the California Housing dataset.
The goal is to compare different models, tune their performance, and evaluate them using proper metrics.

---

Features

* End-to-end ML pipeline
* Data preprocessing using StandardScaler
* Model comparison (KNN vs Random Forest)
* Hyperparameter tuning using GridSearchCV
* Model evaluation using MSE and R² score
* Visualization of predictions

---

Dataset

* Source: California Housing dataset (from sklearn)
* Features include:

  * Median income
  * House age
  * Number of rooms
  * Population
  * Location-based attributes

---

Models Used
1. K-Nearest Neighbors (Baseline)

* Simple distance-based model
* Sensitive to feature scaling

2. Random Forest Regressor (Final Model)

* Ensemble learning method
* Handles complex patterns better
* Less sensitive to scaling

---

 Hyperparameter Tuning

Used **GridSearchCV** with 3-fold cross-validation to find optimal parameters.

### Best Parameters (Random Forest):

* n_estimators: 100
* max_depth: 20

---

 Results

| Model         | MSE   | R² Score |
| ------------- | ----- | -------- |
| KNN           | ~0.39 | ~0.69    |
| Random Forest | ~0.26 | ~0.80    |

 Final Model:

**Random Forest Regressor** was selected due to better performance.

---

Evaluation Metrics

* **Mean Squared Error (MSE):** Measures average squared prediction error
* **R² Score:** Measures how well the model explains the data

---

Visualization

Scatter plot of Actual vs Predicted values:

* Points closer to diagonal → better predictions
* Some deviation observed due to dataset limitations (capped values)

---

Observations

* The dataset contains capped house prices (max value = 5.0)
* This creates a visible pattern in predictions
* This is a dataset limitation, not an outlier issue

---

How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

Project Structure

```
house-price-predictor/
│
├── main.py
├── requirements.txt
└── README.md
```

---

Key Learnings

* Importance of preprocessing (scaling)
* Difference between models (KNN vs Random Forest)
* Hyperparameter tuning improves performance
* Proper evaluation is crucial in ML

---

Future Improvements

* Try more advanced models (Gradient Boosting, XGBoost)
* Use a real-world dataset (Kaggle)
* Deploy as a web application

---


