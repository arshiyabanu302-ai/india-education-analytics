
import streamlit as st
import pandas as pd
import plotly.express as px
import folium
import joblib
import os
import json

from streamlit_folium import st_folium


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="India Education Analytics",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. FILE PATHS
# ==========================================

DATA_PATH = "dataset/literacy_rate_cleaned.csv"
GEOJSON_PATH = "dataset/india_2011_states.geojson"
MODEL_FOLDER = "models"
EVALUATION_PATH = "model_evaluation.csv"


# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    st.error("Literacy dataset not found!")
    st.stop()

df = pd.read_csv(DATA_PATH)

years = [
    "1951", "1961", "1971", "1981",
    "1991", "2001", "2011"
]

for year in years:
    df[year] = pd.to_numeric(
        df[year],
        errors="coerce"
    )

if "State/ UTs" not in df.columns:
    st.error("State/ UTs column is missing from dataset!")
    st.stop()


# ==========================================
# 4. DASHBOARD TITLE
# ==========================================

st.title("📚 India Education Analytics Dashboard")

st.write(
    "Explore historical literacy rates across "
    "Indian states and union territories using "
    "data analytics and machine learning."
)

st.divider()


# ==========================================
# 5. STATE SELECTION
# ==========================================

states = sorted(
    df["State/ UTs"].dropna().unique()
)

selected_state = st.selectbox(
    "Select an Indian State / UT",
    states
)

state_data = df[
    df["State/ UTs"] == selected_state
]


# ==========================================
# 6. STATE LITERACY ANALYSIS
# ==========================================

if not state_data.empty:

    row = state_data.iloc[0]

    st.subheader(
        f"Literacy Analysis: {selected_state}"
    )

    latest_rate = row["2011"]

    if pd.notna(latest_rate):

        st.metric(
            "Literacy Rate (2011)",
            f"{latest_rate:.2f}%"
        )

    else:
        st.warning(
            "2011 literacy data is unavailable."
        )

    # Historical trend data

    trend_data = pd.DataFrame({
        "Year": [int(year) for year in years],
        "Literacy Rate": [
            row[year] for year in years
        ]
    })

    trend_data = trend_data.dropna()

    st.subheader("Historical Literacy Trend")

    fig = px.line(
        trend_data,
        x="Year",
        y="Literacy Rate",
        markers=True,
        title=f"Historical Literacy Trend - {selected_state}"
    )

    fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Literacy Rate (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 7. STATE-WISE LITERACY COMPARISON
# ==========================================

st.divider()

st.subheader(
    "📊 State-wise Literacy Comparison (2011)"
)

comparison = df[
    ["State/ UTs", "2011"]
].dropna()

comparison = comparison.sort_values(
    by="2011",
    ascending=False
)

bar_fig = px.bar(
    comparison,
    x="State/ UTs",
    y="2011",
    title="Literacy Rate Across Indian States (2011)",
    color="2011",
    color_continuous_scale="Viridis"
)

bar_fig.update_layout(
    xaxis_title="State / Union Territory",
    yaxis_title="Literacy Rate (%)",
    xaxis_tickangle=-45
)

st.plotly_chart(
    bar_fig,
    use_container_width=True
)


# ==========================================
# 8. INTERACTIVE INDIA LITERACY MAP
# ==========================================

st.divider()

st.header("🗺️ Interactive India Literacy Map")

if not os.path.exists(GEOJSON_PATH):

    st.error("Historical India map file not found!")

else:

    with open(
        GEOJSON_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        india_geojson = json.load(file)

    india_map = folium.Map(
        location=[22.5, 82.0],
        zoom_start=5,
        tiles="OpenStreetMap"
    )

    # Clean state names

    def clean_name(name):

        return "".join(
            character.lower()
            for character in str(name)
            if character.isalnum()
        )

    # Create literacy lookup

    literacy_lookup = {}

    for _, record in df.iterrows():

        state_name = clean_name(
            record["State/ UTs"]
        )

        rate = record["2011"]

        if pd.notna(rate):

            literacy_lookup[state_name] = float(rate)

    # State name mapping

    state_name_mapping = {
        "andamanandnicobar":
            "andamanandnicobarislands",

        "orissa":
            "odisha",

        "uttaranchal":
            "uttarakhand"
    }

    # Match GeoJSON states

    for feature in india_geojson["features"]:

        geo_name = clean_name(
            feature["properties"]["NAME_1"]
        )

        lookup_name = state_name_mapping.get(
            geo_name,
            geo_name
        )

        rate = literacy_lookup.get(lookup_name)

        feature["properties"]["literacy_rate"] = (
            rate if rate is not None else "No data"
        )

        feature["properties"]["map_rate"] = rate

    # Map colours

    def get_color(rate):

        if rate is None:
            return "#808080"

        elif rate >= 80:
            return "#008000"

        elif rate >= 65:
            return "#FFFF00"

        else:
            return "#FF0000"

    def style_function(feature):

        rate = feature["properties"]["map_rate"]

        return {
            "fillColor": get_color(rate),
            "color": "black",
            "weight": 1,
            "fillOpacity": 0.7
        }

    folium.GeoJson(
        india_geojson,
        name="Literacy Rate",
        style_function=style_function,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "NAME_1",
                "literacy_rate"
            ],
            aliases=[
                "State:",
                "Literacy Rate (%):"
            ],
            localize=True
        )
    ).add_to(india_map)

    folium.LayerControl().add_to(india_map)

    st_folium(
        india_map,
        width=None,
        height=600,
        key="india_literacy_map"
    )

    st.markdown("### Map Legend")

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown("🟩 **80% and above**")
    col2.markdown("🟨 **65% to 79.99%**")
    col3.markdown("🟥 **Below 65%**")
    col4.markdown("⬜ **No matching data**")


# ==========================================
# 9. MACHINE LEARNING PREDICTION
# ==========================================

st.divider()

st.header(
    "🤖 Literacy Rate Prediction Using Machine Learning"
)

st.write(
    "Predict literacy rates for different states "
    "using trained Linear Regression models."
)

# Select prediction year

prediction_year = st.slider(
    "Select Prediction Year",
    min_value=2012,
    max_value=2035,
    value=2025,
    key="prediction_year"
)

# Create model filename

model_filename = (
    selected_state.strip()
    .lower()
    .replace(" ", "_")
    .replace("/", "_")
    + "_model.pkl"
)

model_path = os.path.join(
    MODEL_FOLDER,
    model_filename
)


# ==========================================
# 10. MODEL PERFORMANCE EVALUATION
# ==========================================

st.subheader("📊 Machine Learning Model Performance")

if os.path.exists(EVALUATION_PATH):

    evaluation_df = pd.read_csv(EVALUATION_PATH)

    state_evaluation = evaluation_df[
        evaluation_df["State"] == selected_state
    ]

    if not state_evaluation.empty:

        metrics = state_evaluation.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "MAE",
            f"{metrics['MAE']:.3f}"
        )

        col2.metric(
            "RMSE",
            f"{metrics['RMSE']:.3f}"
        )

        col3.metric(
            "R² Score",
            f"{metrics['R2_Score']:.3f}"
        )

        st.caption(
            "Metrics are based on Leave-One-Out "
            "Cross-Validation using historical observations. "
            "They do not guarantee future prediction accuracy."
        )

    else:

        st.warning(
            "Evaluation results are not available for this state."
        )

else:

    st.warning(
        "Model evaluation file not found. "
        "Run train_model.py first."
    )


# ==========================================
# 11. PREDICTION BUTTON
# ==========================================

if st.button(
    "Predict Literacy Rate",
    key="predict_button"
):

    if os.path.exists(model_path):

        try:

            # Load trained model

            state_model = joblib.load(model_path)

            # Prepare future year

            future_data = pd.DataFrame({
                "Year": [prediction_year]
            })

            # Generate prediction

            prediction = state_model.predict(
                future_data
            )

            predicted_rate = float(prediction[0])

            # Validate prediction

            if predicted_rate < 0 or predicted_rate > 100:

                st.error(
                    "The model generated an unrealistic "
                    "literacy rate outside the 0–100% range."
                )

            else:

                st.success(
                    "Prediction completed successfully!"
                )

                st.metric(
                    label=(
                        f"{selected_state} Predicted "
                        f"Literacy Rate ({prediction_year})"
                    ),
                    value=f"{predicted_rate:.2f}%"
                )

                st.write(
                    f"Selected State: **{selected_state}**"
                )

                st.write(
                    f"Prediction Year: **{prediction_year}**"
                )

                st.write(
                    "Model Used: **Linear Regression**"
                )

                st.warning(
                    "This is an educational estimate based "
                    "on historical data, not an official "
                    "future literacy forecast."
                )

                # ==================================
                # HISTORICAL VS PREDICTED GRAPH
                # ==================================

                st.subheader(
                    "Historical vs Predicted Literacy Rate"
                )

                historical_data = pd.DataFrame({
                    "Year": [
                        int(year) for year in years
                    ],
                    "Literacy Rate": [
                        row[year] for year in years
                    ],
                    "Type": "Historical"
                })

                historical_data = historical_data.dropna()

                predicted_data = pd.DataFrame({
                    "Year": [prediction_year],
                    "Literacy Rate": [predicted_rate],
                    "Type": ["Predicted"]
                })

                graph_data = pd.concat(
                    [
                        historical_data,
                        predicted_data
                    ],
                    ignore_index=True
                )

                prediction_fig = px.line(
                    graph_data,
                    x="Year",
                    y="Literacy Rate",
                    color="Type",
                    markers=True,
                    title=(
                        f"Historical and Predicted "
                        f"Literacy Rate - {selected_state}"
                    )
                )

                prediction_fig.update_layout(
                    xaxis_title="Year",
                    yaxis_title="Literacy Rate (%)"
                )

                st.plotly_chart(
                    prediction_fig,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )

    else:

        st.error(
            f"Model file not found: {model_filename}"
        )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "India Education Analytics | "
    "Python | Pandas | NumPy | "
    "Plotly | Folium | Streamlit | "
    "Scikit-learn"
)

# ==========================================
# ACTUAL VS PREDICTED ANALYSIS
# ==========================================

st.divider()

st.header("Actual vs Predicted Literacy Rate")

if os.path.exists("actual_vs_predicted.csv"):

    prediction_df = pd.read_csv(
        "actual_vs_predicted.csv"
    )

    state_predictions = prediction_df[
        prediction_df["State"] == selected_state
    ]

    if not state_predictions.empty:

        fig = px.line(
            state_predictions,
            x="Year",
            y=[
                "Actual_Literacy_Rate",
                "Predicted_Literacy_Rate"
            ],
            markers=True,
            title=f"Actual vs Predicted - {selected_state}"
        )

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Literacy Rate (%)",
            legend_title="Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning(
            "No prediction comparison available for this state."
        )

else:
    st.warning(
        "actual_vs_predicted.csv file not found."
    )
