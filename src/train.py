import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import mlflow
import mlflow.sklearn





ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "housing.csv"
PLOTS_DIR = ROOT / "artifacts" / "plots"
PLOTS_DIR.mkdir(parents= True, exist_ok= True)
PRED_DIR = ROOT / "artifacts" / "predictions"
PRED_DIR.mkdir(parents= True, exist_ok= True)

mlflow.set_experiment("First_Experiment")

df = pd.read_csv(DATA_PATH)
print(f"{df.head()}, \n")
print(f"{df.dtypes}, \n")
df.info()
print(f"{df.describe()}, \n")

print(f"{df.isna().sum()}, \n")
print(f"All duplicates: {df.duplicated().sum()}, \n")
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
print(f"{df.isna().sum()}, \n")

categorical = ["ocean_proximity"]
numerical = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"]
preprocessor = ColumnTransformer(
    transformers= [
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown= "ignore"), categorical)
    ]
)
X = df.drop("median_house_value", axis= 1)
y = df["median_house_value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 42)

with mlflow.start_run(run_name= "LinearRegression"):

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    predictions = pd.DataFrame({
        "Actual": y_test,
        "Prediction": y_pred
    })
    predictions.to_csv(PRED_DIR / "predictions_lin.csv", index= False)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mlflow.log_metrics({
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })
    
    mlflow.log_artifact(PRED_DIR / "predictions_lin.csv")
    mlflow.sklearn.log_model(pipeline, "model")

    print(f"{mae} \n")
    print(f"{rmse} \n")
    print(f"{r2} \n")

with mlflow.start_run(run_name= "RandomForestRegressor"):

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators= 100, random_state= 42))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    prediction = pd.DataFrame({
        "Actual": y_test,
        "Prediction": y_pred
    })
    prediction.to_csv(PRED_DIR / "predictions_randforest.csv", index= False)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })
    importance = importance.sort_values(
        by= "Importance",
        ascending= False
    )

    plt.figure(figsize=(8,6))
    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance_randforest.png")

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)   

    mlflow.log_params({
        "n_estimators": 100,
        "random_state": 42
    })
    mlflow.log_metrics({
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })
    
    mlflow.log_artifact(PRED_DIR / "predictions_randforest.csv")
    mlflow.log_artifact(PLOTS_DIR / "feature_importance_randforest.png")

    mlflow.sklearn.log_model(pipeline, "model")

    print(f"{mae} \n")
    print(f"{rmse} \n")
    print(f"{r2} \n")

with mlflow.start_run(run_name= "XGBRegressor"):

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(n_estimators= 100, max_depth= 6, learning_rate= 0.1, random_state= 42))
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    prediction = pd.DataFrame({
        "Actual": y_test,
        "Prediction": y_pred
    })
    prediction.to_csv(PRED_DIR / "predictions_xgb.csv", index= False)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })
    importance = importance.sort_values(
        by= "Importance",
        ascending= False
    )

    plt.figure(figsize=(8,6))
    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance_xgb.png")

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mlflow.log_params({
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42
    })
    mlflow.log_metrics({
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })
    mlflow.log_artifact(PLOTS_DIR / "feature_importance_xgb.png")
    mlflow.log_artifact(PRED_DIR / "predictions_xgb.csv")
    mlflow.sklearn.log_model(pipeline, "model", serialization_format="cloudpickle")

    print(f"{mae} \n")
    print(f"{rmse} \n")
    print(f"{r2} \n")