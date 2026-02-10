# 🚗 MPG Mileage Impact Predictor

An AI-powered Streamlit web application that predicts whether a vehicle has **positive** or **negative** mileage impact based on its specifications using Machine Learning.

## Features
- **Predict** mileage impact using Logistic Regression or KNN
- **Data Explorer** with interactive Plotly visualizations (distributions, correlations, 3D scatter)
- **Model Performance** dashboard (accuracy, confusion matrices, radar charts, feature importance)
- **Beautiful UI** with glassmorphism, gradient animations, and motion graphics

## Tech Stack
- Python, Streamlit, Scikit-learn, Plotly, Pandas, NumPy

## Dataset
Auto-MPG dataset from UCI ML Repository — 398 records of vehicle fuel efficiency from the 1970s–80s.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push to GitHub and connect to [Streamlit Community Cloud](https://share.streamlit.io).
