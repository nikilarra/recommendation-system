import streamlit as st
import pandas as pd
import joblib
from surprise import Dataset, Reader
from src.hybrid_recommender import recommend

st.title("Recommendation System")

# User ID input with placeholder
user_id = st.text_input("Enter User ID (e.g., C0001):")

# Category input as dropdown list
categories = ['Electronics', 'Books', 'Beauty & Personal Care', 'Fashion', 'Home & Kitchen']
category = st.selectbox("Choose Category:", categories)

# Choice of model
option = st.radio(
    "Choose recommendation type:",
    ("User-based", "Item-based", "Hybrid")
)

# Slider for hybrid weights (only visible if Hybrid is selected)
w_user, w_item = 0.5, 0.5
if option == "Hybrid":
    w_user = st.slider("Weight for User-based model", 0.0, 1.0, 0.5, 0.1)
    w_item = 1.0 - w_user
    st.write(f"⚖️ Current weights → User: {w_user:.1f}, Item: {w_item:.1f}")

if st.button("Get Recommendations"):
    # Load data and models
    df = pd.read_csv("artifacts/data/ecommerce_recommendation_interactions.csv")
    user_model = joblib.load("artifacts/models/user_model.pkl")
    item_model = joblib.load("artifacts/models/item_model.pkl")

    reader = Reader(rating_scale=(1,5))
    data = Dataset.load_from_df(df[['customer_id','product_id','rating']], reader)
    trainset = data.build_full_trainset()

    # Generate recommendations based on choice
    if option == "User-based":
        recs = recommend(user_model, None, trainset, df, user_id, category, n=5, w_user=1.0, w_item=0.0)
    elif option == "Item-based":
        recs = recommend(None, item_model, trainset, df, user_id, category, n=5, w_user=0.0, w_item=1.0)
    else:  # Hybrid
        recs = recommend(user_model, item_model, trainset, df, user_id, category, n=5, w_user=w_user, w_item=w_item)

    # Rename column for clarity
    recs = recs.rename(columns={"score": "rating"})

    st.write("Top 5 Recommendations:")
    st.dataframe(recs)
