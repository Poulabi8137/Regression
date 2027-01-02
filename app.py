
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import io

# App Title
st.title("📈 Simple Linear Regression - Salary Prediction")

# Step 1: Load and Display Data
st.header("Step 1: Load and Display Data")
uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is not None:

    # Read CSV safely
    try:
        data = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
        st.error("Unable to read the CSV file. Please upload a valid CSV.")
        st.stop()

    # Validate required columns
    required_columns = {"YearsExperience", "Salary"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        st.error(
            f"Missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
        st.info(
            "Your CSV must contain YearsExperience and Salary columns."
        )
        st.stop()

    st.success("✅ Dataset columns validated successfully!")

    # Step 1.1: Data Quality Analysis
    st.subheader("🔍 Data Quality Analysis")

    original_rows = len(data)
    feature_columns = ["YearsExperience", "Salary"]

    # Missing value handling
    missing_values = data[feature_columns].isnull().sum()

    if missing_values.sum() > 0:

        st.warning("Missing values detected in the dataset.")

        st.dataframe(
            missing_values.rename("Missing Values").to_frame()
        )

        data = data.dropna(subset=feature_columns).copy()

        st.info(
            f"Removed {original_rows - len(data)} incomplete records."
        )

    else:
        st.success("✅ No missing values detected!")

    # Step 1.2: Numeric Input Validation
    st.subheader("🔢 Numeric Input Validation")

    rows_before_validation = len(data)

    # Convert required columns into numeric values
    for column in feature_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Replace infinite values with missing values
    data[feature_columns] = data[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove invalid numeric records
    data = data.dropna(subset=feature_columns).copy()

    # Remove negative experience and salary values
    data = data[
        (data["YearsExperience"] >= 0) &
        (data["Salary"] >= 0)
    ].copy()

    invalid_rows = rows_before_validation - len(data)

    if invalid_rows > 0:
        st.warning(
            f"Removed {invalid_rows} invalid numeric records."
        )
    else:
        st.success("✅ All numeric values are valid!")

    # Ensure sufficient valid data
    if len(data) < 10:
        st.error(
            "At least 10 valid records are required "
            "for model training and evaluation."
        )
        st.stop()

    # Dataset Summary
    col1, col2, col3 = st.columns(3)

    col1.metric("Original Records", original_rows)
    col2.metric("Valid Records", len(data))
    col3.metric("Removed Records", original_rows - len(data))

    st.dataframe(data)

    # Step 2: Visualize the Data
    st.header("Step 2: Visualize Salary vs Experience")

    fig, ax = plt.subplots()

    ax.scatter(
        data["YearsExperience"],
        data["Salary"],
        color="blue"
    )

    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")
    ax.set_title("Scatter Plot")

    st.pyplot(fig)

    # Step 3: Train the Model
    st.header("Step 3: Train Linear Regression Model")

    X = data[["YearsExperience"]]
    y = data["Salary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    st.success("✅ Model Trained Successfully!")

    # Model Performance Metrics
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    st.subheader("📊 Model Performance on Test Set")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("R² Score", f"{r2:.3f}")
    metric2.metric("MAE", f"₹{mae:,.2f}")
    metric3.metric("RMSE", f"₹{rmse:,.2f}")

    with st.expander("📚 Understand Evaluation Metrics"):
        st.markdown("""
        - **R² Score:** Measures model performance
          relative to predicting the mean salary.
          A score closer to 1 is better.
          Negative scores indicate poor performance.

        - **Mean Absolute Error (MAE):** Measures
          the average absolute difference between
          actual and predicted salaries.
          Lower values are better.

        - **Mean Squared Error (MSE):** Measures
          the average squared prediction error.

        - **Root Mean Squared Error (RMSE):**
          Measures prediction error in the original
          salary units and penalizes larger errors
          more heavily. Lower values are better.
        """)

        st.write(f"**Mean Squared Error:** {mse:,.2f}")

    # Step 4: Visualize Regression Line
    st.header("Step 4: Visualize Regression Line")

    fig2, ax2 = plt.subplots()

    ax2.scatter(
        X, y,
        color="blue",
        label="Actual Data"
    )

    ax2.plot(
        X,
        model.predict(X),
        color="red",
        label="Regression Line"
    )

    ax2.set_xlabel("Years of Experience")
    ax2.set_ylabel("Salary")
    ax2.set_title("Regression Line vs Actual Data")
    ax2.legend()

    st.pyplot(fig2)

    # Residuals Plot
    st.subheader("Residual Plot")

    residuals = y_test - y_pred

    fig3, ax3 = plt.subplots()

    ax3.scatter(y_pred, residuals)

    ax3.axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    ax3.set_xlabel("Predicted Salary")
    ax3.set_ylabel("Residuals")
    ax3.set_title("Residuals vs Predicted")

    st.pyplot(fig3)

    # Display Model Equation
    st.subheader("📌 Model Equation")

    coef = model.coef_[0]
    intercept = model.intercept_

    st.write(
        f"**Salary = {coef:.2f} × "
        f"YearsExperience + {intercept:.2f}**"
    )

    # Step 5: Predict Salary
    st.header("Step 5: Predict Salary")

    experience = st.slider(
        "Select years of experience:",
        min_value=0.0,
        max_value=20.0,
        step=0.1,
        value=5.0
    )

    if st.button("Predict Salary"):

        prediction_input = pd.DataFrame({
            "YearsExperience": [experience]
        })

        prediction = model.predict(prediction_input)

        st.success(
            f"🎯 Predicted Salary: ₹{prediction[0]:,.2f}"
        )

        # Benchmark Comparison
        st.subheader("📍 Benchmark Comparison")

        avg_salaries = (
            data.groupby("YearsExperience")["Salary"]
            .mean()
            .reset_index()
        )

        benchmark_salary = avg_salaries[
            avg_salaries["YearsExperience"] == round(experience, 1)
        ]

        if not benchmark_salary.empty:

            st.info(
                f"**Average Salary for {experience} years:** "
                f"₹{benchmark_salary['Salary'].values[0]:,.2f}"
            )

        else:
            st.warning(
                "No benchmark available for this experience level."
            )

        # Download Prediction
        st.subheader("📥 Download Prediction")

        output = pd.DataFrame({
            "YearsExperience": [experience],
            "PredictedSalary": [prediction[0]]
        })

        buffer = io.BytesIO()
        output.to_csv(buffer, index=False)
        buffer.seek(0)

        st.download_button(
            label="Download CSV",
            data=buffer,
            file_name="salary_prediction.csv",
            mime="text/csv"
        )
