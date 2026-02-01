import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("air_quality_cleaned.csv")

# Drop unused columns
df = df.drop(columns=["City", "Date", "AQI"])

# Encode target
le = LabelEncoder()
df["AQI_Bucket"] = le.fit_transform(df["AQI_Bucket"])

X = df.drop("AQI_Bucket", axis=1)
y = df["AQI_Bucket"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
import joblib

joblib.dump(model, "aqi_model.pkl")
joblib.dump(le, "label_encoder.pkl")
