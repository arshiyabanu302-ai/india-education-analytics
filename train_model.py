
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = "dataset/literacy_rate_cleaned.csv"

df = pd.read_csv(DATA_PATH)

years = [
    "1951", "1961", "1971",
    "1981", "1991", "2001", "2011"
]

# ==========================================
# 2. DATA CLEANING
# ==========================================

if "State/ UTs" not in df.columns:
    raise ValueError("State/ UTs column is missing!")

for year in years:
    if year not in df.columns:
        raise ValueError(f"{year} column is missing!")

    df[year] = pd.to_numeric(
        df[year],
        errors="coerce"
    )

# Remove duplicate states
df = df.drop_duplicates(
    subset=["State/ UTs"]
)

# Create models folder
os.makedirs("models", exist_ok=True)

# ==========================================
# 3. MODEL TRAINING
# ==========================================

results = []
prediction_results = []

print("\nINDIA LITERACY RATE MODEL TRAINING")
print("=" * 50)

for index, row in df.iterrows():

    state = str(row["State/ UTs"]).strip()

    literacy_values = []

    for year in years:

        value = row[year]

        if pd.notna(value):

            # Validate literacy rate
            if 0 <= value <= 100:

                literacy_values.append(
                    (int(year), float(value))
                )

    # Check sufficient observations
    if len(literacy_values) < 4:

        print(
            f"Skipping {state}: "
            "insufficient valid observations"
        )

        continue

    # Create state dataset
    data = pd.DataFrame(
        literacy_values,
        columns=["Year", "Literacy_Rate"]
    )

    data = data.sort_values("Year")

    X = data[["Year"]]
    y = data["Literacy_Rate"]

    # ======================================
    # 4. WALK-FORWARD VALIDATION
    # ======================================

    actual_values = []
    predicted_values = []

    for i in range(3, len(data)):

        train_data = data.iloc[:i]
        test_data = data.iloc[[i]]

        validation_model = LinearRegression()

        validation_model.fit(
            train_data[["Year"]],
            train_data["Literacy_Rate"]
        )

        prediction = validation_model.predict(
            test_data[["Year"]]
        )

        actual_values.append(
            test_data["Literacy_Rate"].iloc[0]
        )

        predicted_values.append(
            prediction[0]
        )

    # ======================================
    # 5. MODEL EVALUATION
    # ======================================

    mae = mean_absolute_error(
        actual_values,
        predicted_values
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            predicted_values
        )
    )

    if len(actual_values) >= 2:

        r2 = r2_score(
            actual_values,
            predicted_values
        )

    else:

        r2 = np.nan

    # ======================================
    # 6. SAVE ACTUAL VS PREDICTED VALUES
    # ======================================

    for i in range(len(actual_values)):

        prediction_results.append({

            "State": state,

            "Year": int(
                data.iloc[i + 3]["Year"]
            ),

            "Actual_Literacy_Rate":
                actual_values[i],

            "Predicted_Literacy_Rate":
                predicted_values[i]

        })

    # ======================================
    # 7. TRAIN FINAL MODEL
    # ======================================

    final_model = LinearRegression()

    final_model.fit(X, y)

    # ======================================
    # 8. SAVE TRAINED MODEL
    # ======================================

    filename = (
        state.lower()
        .replace(" ", "_")
        .replace("/", "_")
        + "_model.pkl"
    )

    model_path = os.path.join(
        "models",
        filename
    )

    joblib.dump(
        final_model,
        model_path
    )

    # ======================================
    # 9. STORE EVALUATION RESULTS
    # ======================================

    results.append({

        "State": state,

        "MAE": round(mae, 3),

        "RMSE": round(rmse, 3),

        "R2_Score": round(r2, 3)
        if pd.notna(r2) else np.nan,

        "Validation_Observations":
            len(actual_values)

    })

    print(f"\nState: {state}")
    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2 Score: {r2:.3f}")

    print("-" * 40)

# ==========================================
# 10. SAVE EVALUATION REPORT
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_evaluation.csv",
    index=False
)

# ==========================================
# 11. SAVE PREDICTION COMPARISON
# ==========================================

prediction_df = pd.DataFrame(
    prediction_results
)

prediction_df.to_csv(
    "actual_vs_predicted.csv",
    index=False
)

# ==========================================
# 12. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 50)

print("MODEL TRAINING COMPLETED!")

print(f"Total models trained: {len(results_df)}")

print("\nFiles generated:")

print("1. models/ - Trained model files")

print("2. model_evaluation.csv")

print("3. actual_vs_predicted.csv")

print("\nAll tasks completed successfully!")
