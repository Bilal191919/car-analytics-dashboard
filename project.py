import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle, os

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="Car Analytics Dashboard", layout="wide")
st.title("🚘 Car Analytics & MPG Predictor Dashboard")

MODEL_FILE = "mpg_model.pkl"

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.file_uploader("Upload your car dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df.columns = [c.lower().strip() for c in df.columns]

    # Ensure combination_mpg exists
    if "combination_mpg" not in df.columns:
        if {"city_mpg", "highway_mpg"}.issubset(df.columns):
            df["combination_mpg"] = (df["city_mpg"] + df["highway_mpg"]) / 2
        else:
            st.error("Dataset must contain 'combination_mpg' or both 'city_mpg' and 'highway_mpg'.")
            st.stop()

    # ----------------------------
    # Tabs
    # ----------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Overview", "📈 Trends", "📊 Correlation", "🏆 Leaderboard", "🧠 Predictor"]
    )

    # ----------------------------
    # Overview
    # ----------------------------
    with tab1:
        st.header("📊 Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("🚘 Total Cars", len(df))
        with col2: st.metric("🏷️ Unique Brands", df["make"].nunique() if "make" in df else "N/A")
        with col3:
            city = df["city_mpg"].mean().round(1) if "city_mpg" in df else "N/A"
            hwy = df["highway_mpg"].mean().round(1) if "highway_mpg" in df else "N/A"
            st.metric("⛽ Avg MPG (City/Highway)", f"{city} / {hwy}")
        with col4:
            if "year" in df:
                st.metric("📅 Year Range", f"{df['year'].min()} - {df['year'].max()}")

    # ----------------------------
    # Trends
    # ----------------------------
    with tab2:
        st.header("📈 MPG Trends Over Time")
        if "year" in df:
            trend = df.groupby("year")["combination_mpg"].mean().reset_index()
            st.plotly_chart(px.line(trend, x="year", y="combination_mpg", markers=True), use_container_width=True)

    # ----------------------------
    # Correlation
    # ----------------------------
    with tab3:
        st.header("📊 Correlation Heatmap")
        num_df = df.select_dtypes(include="number")
        if not num_df.empty:
            corr = num_df.corr()
            fig = ff.create_annotated_heatmap(z=corr.values, x=list(corr.columns),
                                              y=list(corr.index), colorscale="Viridis")
            st.plotly_chart(fig, use_container_width=True)

    # ----------------------------
    # Leaderboard
    # ----------------------------
    with tab4:
        st.header("🏆 Fuel Efficiency Leaderboard")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Top 10 Cars by MPG")
            st.dataframe(df.nlargest(10, "combination_mpg"))
        with col2:
            st.write("Bottom 10 Cars by MPG")
            st.dataframe(df.nsmallest(10, "combination_mpg"))

    # ----------------------------
    # Predictor (Auto pickle save/load)
    # ----------------------------
    with tab5:
        st.header("🧠 MPG Predictor")

        base_features = ["cylinders", "displacement", "year"]
        cat_features = [f for f in ["make", "fuel_type", "transmission"] if f in df.columns]
        all_features = base_features + cat_features
        available_features = [f for f in all_features if f in df.columns]

        if len(available_features) >= 2:
            # Check if pickle file exists
            if os.path.exists(MODEL_FILE):
                with open(MODEL_FILE, "rb") as f:
                    model_data = pickle.load(f)
                model = model_data["model"]
                encoders = model_data["encoders"]
                available_features = model_data["features"]
                st.info("✅ Loaded model from pickle file.")
            else:
                # Train new model and save as pickle
                data_ml = df.dropna(subset=available_features + ["combination_mpg"])
                encoders = {}
                for col in cat_features:
                    le = LabelEncoder()
                    data_ml[col] = le.fit_transform(data_ml[col])
                    encoders[col] = le

                X, y = data_ml[available_features], data_ml["combination_mpg"]
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = RandomForestRegressor().fit(X_train, y_train)

                model_data = {"model": model, "encoders": encoders, "features": available_features}
                with open(MODEL_FILE, "wb") as f:
                    pickle.dump(model_data, f)
                st.success("💾 Model trained and saved to pickle file.")

            # User Inputs
            st.subheader("Enter Car Specs")
            inputs = {}

            # Numeric inputs
            cols = st.columns(len([f for f in base_features if f in df.columns]))
            for i, feat in enumerate(base_features):
                if feat in df.columns:
                    min_val, max_val = int(df[feat].min()), int(df[feat].max())
                    default = int(df[feat].median())
                    inputs[feat] = cols[i].number_input(feat.capitalize(), min_val, max_val, default)

            # Categorical inputs
            for feat in cat_features:
                options = list(df[feat].unique())
                choice = st.selectbox(f"Select {feat.capitalize()}", options)
                inputs[feat] = encoders[feat].transform([choice])[0]

            if st.button("🔮 Predict MPG"):
                pred = model.predict([[inputs[f] for f in available_features]])[0]
                st.success(f"Estimated Combined MPG: **{pred:.1f}**")

        else:
            st.warning("Not enough features available for prediction.")

else:
    st.info("👆 Please upload a CSV file to start.")
















