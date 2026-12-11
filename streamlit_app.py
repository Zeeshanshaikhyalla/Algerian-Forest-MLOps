from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "Dataset" / "Algerian_forest_fires_cleaned_dataset.csv"
LABELS = {
    "Temperature": "Temperature (°C)",
    "RH": "Relative humidity (%)",
    "Ws": "Wind speed (km/h)",
    "Rain": "Rainfall (mm)",
    "FFMC": "Fine Fuel Moisture Code (FFMC)",
    "DMC": "Duff Moisture Code (DMC)",
    "ISI": "Initial Spread Index (ISI)",
}
CATEGORIES = {
    "Classes": ("Observed fire status", ("No fire", "Fire")),
    "Region": ("Region", ("Béjaïa", "Sidi Bel Abbès")),
}


@st.cache_resource
def train_model():
    data = pd.read_csv(DATA).drop(columns=["day", "month", "year"])
    data["Classes"] = np.where(data["Classes"].str.contains("not fire"), 0, 1)
    features, _, target, _ = train_test_split(
        data.drop(columns="FWI"), data["FWI"], test_size=0.25, random_state=42
    )
    correlation = features.corr().abs()
    upper_triangle = np.triu(np.ones(correlation.shape, dtype=bool), k=1)
    redundant = correlation.columns[(correlation.where(upper_triangle) > 0.85).any()]
    features = features.drop(columns=redundant)
    scaler = StandardScaler().fit(features)
    model = Ridge(alpha=13).fit(scaler.transform(features), target)
    return model, scaler, features.iloc[0]


st.set_page_config(page_title="Forest Fire Weather Index")
st.title("Fire Weather Index Estimator")
st.html(Path(__file__).resolve().parent / "templates" / "intro.html")

model, scaler, defaults = train_model()
values = {}
with st.form("fwi_inputs"):
    for name, default in defaults.items():
        if name in CATEGORIES:
            label, options = CATEGORIES[name]
            choice = st.selectbox(label, options, index=int(default))
            values[name] = options.index(choice)
        else:
            values[name] = st.number_input(
                LABELS.get(name, name), value=float(default), format="%.2f"
            )
    submitted = st.form_submit_button("Predict FWI", type="primary")

if submitted:
    sample = pd.DataFrame([values], columns=defaults.index)
    if np.isfinite(sample.to_numpy(dtype=float)).all():
        prediction = model.predict(scaler.transform(sample))[0]
        st.metric("Estimated Fire Weather Index", f"{prediction:.2f}")
    else:
        st.error("Enter a finite number in every numeric field.")

st.caption(
    "Data adapted from [Faroudja Abid (2019), Algerian Forest Fires, UCI]"
    "(https://doi.org/10.24432/C5KW4N) under [CC BY 4.0]"
    "(https://creativecommons.org/licenses/by/4.0/)."
)

