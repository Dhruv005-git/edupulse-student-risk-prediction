
# EduPulse – Student Academic Risk Prediction

EduPulse is a machine learning-based web application that predicts whether a student may be at academic risk based on demographic, family, and study-related factors.

The project uses **Logistic Regression implemented from scratch using NumPy**, with a React frontend and Flask backend. It aims to help identify students who may benefit from additional academic support.

## Features

- Predicts whether a student is potentially at academic risk.
- Logistic Regression implemented from scratch using NumPy.
- Handles class imbalance using balanced class weights.
- Standardizes numerical features using training-set statistics.
- Provides prediction probabilities and risk classification.
- Interactive web interface built with React.
- Flask REST API for serving predictions.

## Sceenshots

<img width="1879" height="906" alt="image" src="https://github.com/user-attachments/assets/16d4c7d7-a40d-43cc-b7ba-b289e18bfda9" />
<img width="1485" height="694" alt="image" src="https://github.com/user-attachments/assets/131d8063-4702-4bf7-a855-b98e6a14e976" />
<img width="1473" height="787" alt="image" src="https://github.com/user-attachments/assets/ac8ee140-6ef6-4e14-ba2a-fc478351a5ae" />


## Tech Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, CSS, Vite |
| Backend | Python, Flask, Flask-CORS |
| Machine Learning | NumPy, Pandas, Scikit-learn (for experimentation and evaluation) |
| Model | Logistic Regression implemented from scratch |
| Dataset | UCI Student Performance Dataset |

## Project Structure

```text
student-risk-prediction/
│
├── ml/
│   ├── data/
│   │   └── student-por.csv
│   ├── artifacts/
│   ├── preprocessing.py
│   ├── logistic_regression.py
│   ├── train.py
│   ├── final_train.py
│   ├── evaluate_model.py
│   ├── compare_balancing.py
│   ├── tune_thresholds.py
│   ├── cross_validation.py
│   ├── visualize_dataset.py
│   └── feature_insights.py
│
├── backend/
│   └── app.py
│
├── frontend/
│   ├── src/
│   ├── package.json
│   └── ...
│
└── README.md
```

## Dataset

The project uses the **Student Performance Dataset (Portuguese language subject)** from the UCI Machine Learning Repository.

- Total records: 649
- Original attributes: 33
- Selected input features: 11
- Target variable: Academic risk

### Target Definition

The target is derived from the final grade (`G3`):

- `G3 < 10` → At Risk (1)
- `G3 >= 10` → Not At Risk (0)

The final grade is excluded from the input features to avoid directly using the outcome being predicted.

### Input Features

| Feature | Description |
|---|---|
| age | Student's age |
| Medu | Mother's education |
| Fedu | Father's education |
| traveltime | Travel time to school |
| studytime | Weekly study time |
| failures | Number of past class failures |
| absences | Number of school absences |
| schoolsup | Extra educational support |
| famsup | Family educational support |
| internet | Internet access at home |
| higher | Intention to pursue higher education |

## Machine Learning Approach

### 1. Data Preprocessing

- Loaded and processed the dataset using Pandas.
- Converted binary Yes/No features into numerical values.
- Created a binary target based on final grades.
- Used stratified splitting to maintain class distribution.
- Applied feature standardization using training-set mean and standard deviation.
- Avoided data leakage by fitting preprocessing parameters only on training data.

### 2. Logistic Regression From Scratch

Implemented Logistic Regression using NumPy without relying on a prebuilt Logistic Regression estimator.

The implementation includes:

- Sigmoid activation function.
- Binary cross-entropy loss.
- Full-batch gradient descent.
- L2 regularization.
- Balanced class weights.
- Probability-based predictions with a configurable threshold.

The model calculates:

**Linear combination:**

`z = Xw + b`

**Sigmoid function:**

`P(y=1) = 1 / (1 + e^(-z))`

### 3. Handling Class Imbalance

The dataset contains significantly fewer at-risk students than students who are not at risk.

To address this, balanced class weights were used during training so that errors on the minority class receive greater importance.

### 4. Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Stratified 5-Fold Cross-Validation

## Results

### Final Test Set Performance

| Metric | Score |
|---|---:|
| Accuracy | 76.15% |
| Precision | 33.33% |
| Recall | 55.00% |
| F1-Score | 41.51% |
| ROC-AUC | 77.09% |

### Confusion Matrix

| | Predicted Not At Risk | Predicted At Risk |
|---|---:|---:|
| Actual Not At Risk | 88 | 22 |
| Actual At Risk | 9 | 11 |

### 5-Fold Cross-Validation

| Metric | Mean Score |
|---|---:|
| Accuracy | 75.34% |
| Precision | 32.92% |
| Recall | 57.50% |
| F1-Score | 41.76% |
| ROC-AUC | 77.43% |

*Note: The test results are exploratory because the test set was inspected during development. They should not be treated as an untouched independent benchmark.*

## Running the Project Locally

### Prerequisites

- Python 3.x
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Dhruv005-git/edupulse-student-risk-prediction.git
cd edupulse-student-risk-prediction
```

### 2. Set Up the Python Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Install backend and ML dependencies:

```bash
pip install numpy pandas flask flask-cors scikit-learn matplotlib
```

### 3. Run the Backend

From the project root:

```bash
python backend/app.py
```

The Flask API runs at:

`http://127.0.0.1:5000`

### 4. Run the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite, usually:

`http://localhost:5173`

## API Endpoint

### POST `/predict`

Accepts student information in JSON format and returns a risk prediction.

Example request:

```json
{
  "age": 17,
  "Medu": 3,
  "Fedu": 2,
  "traveltime": 1,
  "studytime": 2,
  "failures": 0,
  "absences": 4,
  "schoolsup": "no",
  "famsup": "yes",
  "internet": "yes",
  "higher": "yes"
}
```

Example response:

```json
{
  "prediction": 0,
  "label": "Not At Risk",
  "probability": 0.XX,
  "threshold": 0.5,
  "message": "..."
}
```

The probability and message are generated dynamically by the backend.

## Limitations

- The dataset represents Portuguese secondary-school students and may not generalize to other educational systems.
- The dataset is relatively small and imbalanced.
- Model predictions are estimates, not definitive judgments about student performance.
- The model identifies statistical associations and does not establish causation.
- Further validation on larger and more diverse datasets is necessary.

EduPulse should be treated as a decision-support prototype, not a replacement for academic assessment or human intervention.

## Future Improvements

- Evaluate the model on larger and more diverse student datasets.
- Improve minority-class prediction performance.
- Explore additional machine learning algorithms.
- Add student performance trends and explainability features.
- Deploy the application for wider accessibility.

## Dataset Reference

UCI Machine Learning Repository – Student Performance Dataset:

https://archive.ics.uci.edu/dataset/320/student+performance

---

**Built as a machine learning and full-stack development project.**
