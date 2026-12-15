
# Predictive Maintenance Intelligence Platform

An end-to-end machine learning application that predicts industrial machine failures using sensor data and operational parameters. The system uses a Random Forest model, FastAPI backend, and Streamlit frontend to provide real-time failure predictions.

## Features

- Predicts six machine conditions, including normal operation and five failure types.
- Processes machine sensor readings and operational data.
- Uses feature engineering and automated preprocessing.
- Provides real-time predictions through a REST API.
- Interactive Streamlit dashboard for machine analysis.
- Displays prediction results and confidence scores.
- Model explainability using Feature Importance and SHAP.
- Modular machine learning pipeline for training and inference.

## Tech Stack

- **Programming:** Python
- **Machine Learning:** Scikit-learn, Random Forest, XGBoost
- **Data Processing:** Pandas, NumPy
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** Streamlit
- **Explainability:** SHAP
- **Development:** Jupyter Notebook, VS Code

## Dataset

The project uses the AI4I-PMDI predictive maintenance dataset containing 10,000 machine observations.

**Input Features:**
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear
- Machine Type
- System and Control Categories
- Date

**Prediction Classes:**
1. No Failure
2. Heat Dissipation Failure
3. Overstrain Failure
4. Power Failure
5. Tool Wear Failure
6. Random Failures

## Machine Learning Workflow

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature engineering
5. Model training and comparison
6. Model evaluation and explainability
7. Model serialization
8. Real-time prediction through FastAPI

**Engineered Features:**
- Temperature Difference = Process Temperature - Air Temperature
- Power Index = Rotational Speed × Torque
- Date-based features such as Year, Month, Day and Quarter.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 99.25% |
| Macro F1-Score | 65.72% |
| Weighted F1-Score | 98.97% |

**Final Model:** Random Forest Classifier

*Note: The dataset has significant class imbalance. Accuracy alone does not represent the model's ability to detect every failure category.*

## Project Structure

```text
Predictive-Maintenance-Intelligence-Platform/
│
├── app/
│   └── main.py
│
├── artifacts/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   └── label_encoder.pkl
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   └── streamlit_app.py
│
├── notebooks/
│   └── Model Development Notebooks
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model_evaluator.py
│   ├── model_trainer.py
│   ├── pipeline.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── explainability.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Predictive-Maintenance-Intelligence-Platform
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

**Important:** The saved model artifacts were created using Scikit-learn 1.4.2. Use the compatible version:

```bash
python -m pip install scikit-learn==1.4.2
```

### 4. Run the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5. Run the Streamlit Frontend

Open another terminal and run:

```bash
streamlit run frontend/streamlit_app.py
```

Application URL:

```text
http://localhost:8501
```

## System Architecture

```text
Machine Sensor Inputs
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
Random Forest Model
        |
        v
FastAPI Prediction Service
        |
        v
Streamlit Dashboard
        |
        v
Prediction Results
```

## Future Enhancements

- Improve minority-class failure detection.
- Add prediction history and maintenance reports.
- Implement model monitoring and drift detection.
- Improve prediction explanations.
- Enhance dashboard visualizations.
