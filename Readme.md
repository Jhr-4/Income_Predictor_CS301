# Income Classification Model

Dash based application for visualizing & training a income classification model (predicting whether income is >50K) using an user uploaded CSV data file. 

## Features
- User uploaded a CSV dataset
- Interactive exploratory plots: class distribution and box plots
- Select target and features dynamically via the UI
- Train a scikit-learn `Pipeline` (imputation + encoding + decision tree)
- Predict a single instance from a comma-separated input string

## Dataset

This workspace includes the UCI "Adult" dataset files 
- [dataset/adult.data](dataset/adult.data)
- [dataset/adult.names](dataset/adult.names)

Expected CSV column order:
```
age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country, income
```

## Usage

1. Create and activate a virtual environment:

```bash
python -m venv .venv

source .venv/Scripts/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python project.py
```