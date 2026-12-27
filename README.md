# Lendora AI — Educational loan approval prediction prototype.

Lendora AI is a Machine Learning web application that predicts whether a loan application is likely to be **Approved or Rejected** based on applicant details and financial information.

This educational prototype demonstrates how a trained classification model can be integrated into a Flask interface.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## ✨ Features
- Predicts loan approval status (Approved/Rejected).
- Analyzes applicant and financial details.
- Interactive loan application form.
- Displays prediction results.
- Analytics dashboard.
- Light and dark mode.
- Responsive and modern UI.

## 📊 Input Features

The application constructs 13 features in the saved model's expected order:

- Age, gender, education and annual income
- Employment experience and home ownership
- Loan amount, purpose and interest rate
- Loan-to-income ratio (derived from loan amount and annual income)
- Credit history length, credit score and previous default status

## 🛠️ Technologies Used
- Python
- Machine Learning
- Scikit-learn
- Flask
- HTML & CSS
- JavaScript

## 🌐 Live Demo
[Try Lendora AI](https://decisiontree-5.onrender.com/#apply)


## Evaluation, fairness and privacy

The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. The saved model uses encoded applicant categories; mappings should be checked against the original training data. The application can record supplied inputs in a CSV history file, so use **fictional sample inputs only**. This prototype is not validated for lending decisions; actual lending systems require fairness, privacy and compliance reviews.

## 👩‍💻 Author
**Akanksha Aher**

Python | Machine Learning | Data Science

*Note: This project is developed for educational purposes. Predictions are estimates and do not guarantee actual loan approval.*
