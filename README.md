# Aurora Estate — House price estimation using Linear Regression.

A Machine Learning web application that predicts estimated house prices based on property details using a **Linear Regression** model.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## ✨ Features
- Predicts estimated house prices.
- Takes 7 property-related inputs.
- Interactive sliders for property details.
- Displays estimated property value.
- Shows each feature's model-estimated price contribution relative to a reference home.

## 🛠️ Technologies Used
- Python
- Machine Learning
- Linear Regression
- Scikit-learn
- Flask
- HTML & CSS
- Pickle

## 📊 Input Features
- Square Footage
- Bedrooms
- Bathrooms
- Year Built
- Lot Size
- Garage Size
- Neighborhood Quality

## 🌐 Live Demo
[Try Aurora Estate](https://linearprojectlast.onrender.com/)

## 📂 Project Files
- `app.py` – Web application
- `linear.pkl` – Trained Machine Learning model
- `requirements.txt` – Required libraries

## Model and evaluation

The backend loads a trained scikit-learn LinearRegression model and constructs inputs in the expected feature order. Each feature contribution is computed from its regression coefficient and difference from a reference home; these values describe the model, not causal effects.

The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. The result is an educational estimate, not an official property valuation.

## 👩‍💻 Author
**Akanksha Aher**

Python | Machine Learning | Data Science

⭐ Feel free to explore the project and share your feedback!
