import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load model
kmeans = pickle.load(open("kmeans_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load feature names (NO CSV NEEDED)
feature_names = pickle.load(open("features.pkl", "rb"))

st.title("Human Activity Clustering App")

st.write("Enter values for selected features")

# Take only first 10 features for input
selected_features = feature_names[:10]

user_input = {}

for feature in selected_features:
    user_input[feature] = st.number_input(str(feature), value=0.0)

if st.button("Predict Cluster"):
    
    # Create full input with zeros
    full_input = pd.DataFrame(
        np.zeros((1, len(feature_names))),
        columns=feature_names
    )
    
    # Replace selected features with user input
    for feature in selected_features:
        full_input[feature] = user_input[feature]
    
    # Ensure column names are strings
    full_input.columns = full_input.columns.astype(str)
    
    # Scale input
    input_scaled = scaler.transform(full_input)
    
    # Predict
    cluster = kmeans.predict(input_scaled)
    
    st.success(f"Predicted Cluster: {cluster[0]}")