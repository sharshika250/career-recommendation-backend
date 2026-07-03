import joblib
import pandas as pd

model = joblib.load("career_model.pkl")
encoder = joblib.load("career_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

sample1 = {
    "Linguistic":1,
    "Musical":1,
    "Bodily":1,
    "Logical_Thinking":1,
    "Spatial_Visualization":1,
    "Interpersonal":1,
    "Intrapersonal":1,
    "Naturalist":1,
    "P1":1,
    "P2":1,
    "P3":1,
    "P4":1,
    "P5":1,
    "P6":1,
    "P7":1,
    "P8":1
}

sample2 = {
    "Linguistic":10,
    "Musical":10,
    "Bodily":10,
    "Logical_Thinking":10,
    "Spatial_Visualization":10,
    "Interpersonal":10,
    "Intrapersonal":10,
    "Naturalist":10,
    "P1":10,
    "P2":10,
    "P3":10,
    "P4":10,
    "P5":10,
    "P6":10,
    "P7":10,
    "P8":10
}

for sample in [sample1, sample2]:
    df = pd.DataFrame([sample])[feature_names]
    pred = model.predict(df)
    print(encoder.inverse_transform(pred)[0])