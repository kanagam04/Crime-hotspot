import streamlit as st
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder

#Load trained model
with open("crime_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

st.set_page_config(page_title="Crime Prediction App", layout="centered")

st.title("🚔 Monthly Crime Prediction")
st.write("Predict monthly crime count using Random Forest Regression")

# -------------------------
# Load Dataset
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("crime_dataset_100k.csv")
    df['date'] = pd.to_datetime(df['date'])

    df['month_year'] = df['date'].dt.to_period('M')
    df_monthly = df.groupby(
        ['month_year', 'neighborhood']
    ).size().reset_index(name='crime_count')

    df_monthly['month'] = df_monthly['month_year'].dt.month
    df_monthly['year'] = df_monthly['month_year'].dt.year

    le = LabelEncoder()
    df_monthly['neighborhood_encoded'] = le.fit_transform(
        df_monthly['neighborhood']
    )

    return df_monthly, le

df, le = load_data()

# -------------------------
# Features & Target
# -------------------------
X = df[['neighborhood_encoded', 'month', 'year']]
y = df['crime_count']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Train Model
# -------------------------
@st.cache_resource
def train_model():
    model = RandomForestRegressor(
        n_estimators=100, random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model()

# -------------------------
# Evaluation
# -------------------------
preds = model.predict(X_test)
mape = np.mean(np.abs((y_test - preds) / y_test))
accuracy = (1 - mape) * 100
r2 = r2_score(y_test, preds)

st.subheader("📊 Model Performance")
st.write(f"**Accuracy (MAPE-based):** {accuracy:.2f}%")
st.write(f"**R² Score:** {r2:.4f}")

# -------------------------
# Prediction Section
# -------------------------
st.subheader("🔮 Predict Monthly Crime")

neighborhood = st.selectbox(
    "Select Neighborhood",
    sorted(df['neighborhood'].unique())
)

month = st.slider("Month", 1, 12, 1)
year = st.slider("Year", int(df.year.min()), 2028, 2023)

if st.button("Predict Crime Count"):
    neighborhood_encoded = le.transform([neighborhood])[0]

    input_data = pd.DataFrame(
        [[neighborhood_encoded, month, year]],
        columns=['neighborhood_encoded', 'month', 'year']
    )

    prediction = model.predict(input_data)[0]

    st.success(
        f"📌 Predicted Crime Count for {year}: **{int(prediction)}**"
    )
