import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
from data_pipeline.train_data import training_parameters
from data_pipeline.data_cleaning import testing_parameters
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import joblib
import pickle


def train_model(csv_path):
    x_train, x_test, y_train, y_test = training_parameters(csv_path)
    model = RandomForestRegressor(random_state=42)
    cv_scores=cross_val_score(
        model,
        x_train,
        y_train,
        cv=5,
        scoring ="r2",
        n_jobs=1
    )
    print(f"Cross-validation R2 scores: {cv_scores}")
    print(f"Mean CV R2 score: {cv_scores.mean()}")
    print(f"Standard Deviation of CV R2 scores: {cv_scores.std()}")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Test R2 Score: {r2}")
    print(f"Test MSE: {mse}")
    print(f"std of predictions: {np.std(y_pred)}")
    return model

def save_model(model, filename):
    joblib.dump(model, filename)
    print(f"Model saved to {filename}")
    

def load_model(filename):
    model = joblib.load(filename)
    print(f"Model loaded from {filename}")
    return model    

def predict_demand(model, csv_path):
    x_test=testing_parameters(csv_path)
    predictions = model.predict(x_test)
    return predictions

def train_graphs(predictions):
    percentiles = [5, 25, 50, 75, 95]
    percentile_values = np.percentile(predictions, percentiles)
    plt.figure(figsize=(12, 6))
    plt.boxplot(
        predictions,
        vert=False,
        patch_artist=True
    )
    for p, value in zip(percentiles, percentile_values):
        plt.axvline(
            value,
            linestyle="--",
            linewidth=1.5,
            label=f"{p}th = {value:.2f}"
        )

    plt.xlabel("Predicted Demand")
    plt.title("Prediction Percentile Analysis")
    plt.legend()
    plt.savefig("prediction_percentiles.png")
    plt.show()
    print("\nPrediction Percentiles")
    print("-" * 30)
    for p, value in zip(percentiles, percentile_values):
        print(f"{p:>2}th Percentile : {value:.2f}")

def graph_predictions(predictions):
    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)
    plt.figure(figsize=(12, 6))
    plt.hist(predictions, bins=40)
    plt.axvline(mean_pred, linestyle="--", linewidth=2,
                label=f"Mean = {mean_pred:.2f}")

    plt.axvline(mean_pred + std_pred, linestyle=":",
                linewidth=2, label=f"+1 Std = {mean_pred + std_pred:.2f}")

    plt.axvline(mean_pred - std_pred, linestyle=":",
                linewidth=2, label=f"-1 Std = {mean_pred - std_pred:.2f}")
    plt.xlabel("Predicted Demand")
    plt.ylabel("Frequency")
    plt.title("Prediction Distribution with Mean and Standard Deviation")
    plt.legend()
    plt.savefig("prediction_distribution_stats.png")
    plt.show()


if __name__ == "__main__":
 model = train_model("data/train.csv")
 save_model(model, "demand_model.joblib")
 demand_model=load_model("demand_model.joblib")
 predictions=predict_demand(demand_model,"data/test.csv")
 demand_scaler=pickle.load(open("encoders/demand_scaler.pkl", "rb"))
 predictions = demand_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
 print(f"The predicted demand for the test set is: {predictions}")
 print(f"std of predictions: {np.std(predictions)}")
 print(f"mean of predictions: {np.mean(predictions)}")
 print(f"max of predictions: {np.max(predictions)}")
 print(f"min of predictions: {np.min(predictions)}")
 graph_predictions(predictions)
 train_graphs(predictions)
 print("The end of the program ")
 