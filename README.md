# MLflow Practice

This project demonstrates a complete Machine Learning workflow using **MLflow** for experiment tracking and **Docker** for reproducible execution.

The project includes data preprocessing, training multiple regression models, logging metrics and artifacts with MLflow, and running the training pipeline inside a Docker container.

## Project Structure

```text
MLflow_Practice/
│
├── data/
│   └── housing.csv
│
├── src/
│   └── train.py
│
├── notebooks/
│   └── notebook.ipynb
│
├── artifacts/
│   ├── plots/
│   └── predictions/
│
├── mlruns/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Run with Docker

Build the Docker image:

```bash
docker build -t mlflow-practice .
```

Run the training pipeline:

```bash
docker run --rm mlflow-practice
```

The container will automatically:

* load the dataset
* preprocess the data
* train all models
* log experiments to MLflow
* save artifacts (plots and prediction files)

## Model Comparison

| Model             | MAE       | RMSE      | R²        |
| ----------------- | --------- | --------- | --------- |
| Linear Regression | 50,670.74 | 70,060.52 | 0.625     |
| Random Forest     | 31,628.59 | 48,941.95 | 0.817     |
| XGBoost           | 32,612.71 | 48,763.24 | **0.819** |

**Best model:** XGBoost achieved the highest R² score (0.819) and the lowest RMSE among the tested models.
