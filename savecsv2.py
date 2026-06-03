import pandas as pd
import joblib
import pickle
from data_pipeline.data_cleaning import testing_parameters
import joblib

demand_model = joblib.load("best_demand_prediction_model.pkl")
x_test = testing_parameters("data/test.csv")
predictions = demand_model.predict(x_test)
demand_scaler = pickle.load(
    open("encoders/demand_scaler.pkl", "rb")
)

predictions = demand_scaler.inverse_transform(
    predictions.reshape(-1, 1)
).flatten()

test_df = pd.read_csv("data/test.csv")
submission = pd.DataFrame({
    "Index": test_df["Index"],
    "demand": predictions
})

submission.to_csv(
    "submission2.csv",
    index=False
)

print(submission.head())
print(submission.shape)
print("submission2.csv generated ")