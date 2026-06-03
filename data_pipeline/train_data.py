import pandas as pd
import geohash2
import pickle
from sklearn.model_selection import train_test_split

scaler = pickle.load(open("encoders/scaler.pkl", "rb"))
encoder = pickle.load(open("encoders/encoder.pkl", "rb"))
lanescaler = pickle.load(open("encoders/lanescaler.pkl", "rb"))
vehicle_encoder = pickle.load(open("encoders/vehicle_encoder.pkl", "rb"))
landmark_encoder = pickle.load(open("encoders/landmark_encoder.pkl", "rb"))
weather_encoder = pickle.load(open("encoders/weather_encoder.pkl", "rb"))
hours_scaler = pickle.load(open("encoders/hours_scaler.pkl", "rb"))
minutes_scaler = pickle.load(open("encoders/minutes_scaler.pkl", "rb"))
demand_scaler = pickle.load(open("encoders/demand_scaler.pkl", "rb"))

def decode_geo(g):
    lat, lon, _, _ = geohash2.decode_exactly(g)
    return lat, lon

def preprocess(csv_path):
    df = pd.read_csv(csv_path)

    df[["lat", "lon"]] = (
        df["geohash"]
        .apply(lambda x: pd.Series(decode_geo(x)))
    )

    df[["lat", "lon"]] = scaler.transform(df[["lat", "lon"]])

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="%H:%M"
    )

    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute

    df["RoadType"].fillna(
        df["RoadType"].mode()[0],
        inplace=True
    )

    RoadType_encoded = encoder.transform(df[["RoadType"]])
    RoadType_encoded_df = pd.DataFrame(
        RoadType_encoded,
        columns=encoder.get_feature_names_out(),
        index=df.index
    )

    df["NumberofLanes_scaled"] = lanescaler.transform(
        df[["NumberofLanes"]]
    )

    df["LargeVehicles_encoded"] = vehicle_encoder.transform(
        df["LargeVehicles"]
    )

    df["Landmarks_encoded"] = landmark_encoder.transform(
        df["Landmarks"]
    )

    df["Weather"].fillna(
        df["Weather"].mode()[0],
        inplace=True
    )

    Weather_encoded = weather_encoder.transform(
        df[["Weather"]]
    )

    Weather_encoded_df = pd.DataFrame(
        Weather_encoded,
        columns=weather_encoder.get_feature_names_out(),
        index=df.index
    )
    df["Hours_scaled"] = hours_scaler.transform(
        df[["hour"]]
    )
    df["Minutes_scaled"] = minutes_scaler.transform(
        df[["minute"]]
    )

    df.drop(
        columns=[
            "Index",
            "day",
            "geohash",
            "timestamp",
            "RoadType",
            "NumberofLanes",
            "LargeVehicles",
            "Landmarks",
            "Weather",
            "Temperature",
            "hour",
            "minute"
        ],
        inplace=True,
        errors='ignore'
    )

    df_final = pd.concat(
        [df, RoadType_encoded_df, Weather_encoded_df],
        axis=1
    )
    df_final["demand_scaled"]=demand_scaler.transform(df[["demand"]])
    df_final.drop(columns=["demand"], inplace=True,errors='ignore')

    return df_final

def training_parameters(csv_path):
    df_final=preprocess(csv_path)
    x=df_final.drop(columns=["demand_scaled"]).to_numpy()
    y=df_final["demand_scaled"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        x, 
        y, 
        test_size=0.2, 
        random_state=42
    )

    return x_train, x_test, y_train, y_test


