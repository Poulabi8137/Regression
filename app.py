import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import io


# Generate reproducible synthetic sample dataset
def generate_sample_dataset():

    rng = np.random.default_rng(42)

    experience = np.linspace(0.5, 15.0, 30)

    salary = (
        25000
        + experience * 8500
        + rng.normal(0, 5000, size=30)
    )

    return pd.DataFrame({
        "YearsExperience": experience.round(1),
        "Salary": salary.round(2)
    })


# Reset prediction state when dataset changes
def reset_prediction():
    st.session_state["prediction_requested"] = False


# App Title
st.title("📈 Simple Linear Regression - Salary Prediction")

# Step 1: Load and Display Data
st.header("Step 1: Load and Display Data")

# Dataset Selection
st.subheader("📁 Select Dataset Source")

data_source = st.radio(
    "Choose how you want to load your dataset:",
    ["Upload CSV File", "Use Sample Dataset"],
    horizontal=True,
    on_change=reset_prediction
)

# Generate sample dataset
sample_data = generate_sample_dataset()

# Download sample dataset
st.download_button(
    label="📥 Download Sample CSV Dataset",
    data=sample_data.to_csv(index=False),
    file_name="sample_salary_dataset.csv",
    mime="text/csv"
)

st.caption(
    "The sample dataset contains 30 synthetic records "
    "created for educational and demonstration purposes. "
    "It does not represent real employee salaries."
)

data = None

if data_source == "Use Sample Dataset":

    data = sample_data.copy()

    st.success(
        "✅ Sample dataset loaded successfully!"
    )

elif data_source == "Upload CSV File":

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type="csv",
        on_change=reset_prediction
    )

    if uploaded_file is not None:

        # Read CSV safely
        try:
            data = pd.read_csv(uploaded_file)

        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeError
        ):

            st.error(
                "Unable to read the CSV file. "
                "Please upload a valid CSV."
            )

            st.stop()

if data is None:

    st.info(
        "Upload a CSV file or select the sample dataset "
        "to begin your salary prediction analysis."
    )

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


# Step 1.3: Exploratory Data Analysis
st.subheader("📊 Dataset Statistical Analysis")

stat1, stat2, stat3 = st.columns(3)

stat1.metric(
    "Average Salary",
    f"₹{data['Salary'].mean():,.2f}"
)

stat2.metric(
    "Median Salary",
    f"₹{data['Salary'].median():,.2f}"
)

stat3.metric(
    "Average Experience",
    f"{data['YearsExperience'].mean():.2f} years"
)

with st.expander("View Detailed Dataset Statistics"):

    # Descriptive Statistics
    st.markdown("#### Descriptive Statistics")

    statistics = data[
        ["YearsExperience", "Salary"]
    ].describe().round(2)

    st.dataframe(statistics)

    # Correlation Analysis
    st.markdown("#### Correlation Analysis")

    correlation = data["YearsExperience"].corr(
        data["Salary"]
    )

    if pd.isna(correlation):

        st.warning(
            "Correlation is undefined because one "
            "or both variables have no variation."
        )

    else:

        st.metric(
            "Pearson Correlation",
            f"{correlation:.3f}"
        )

        if abs(correlation) >= 0.7:
            strength = "strong"
        elif abs(correlation) >= 0.3:
            strength = "moderate"
        else:
            strength = "weak"

        direction = (
            "positive" if correlation > 0
            else "negative" if correlation < 0
            else "zero"
        )

        st.info(
            f"The dataset shows a {strength} "
            f"{direction} linear correlation."
        )

    st.caption(
        "Correlation describes association and "
        "does not establish causation."
    )

    # Salary Distribution
    st.markdown("#### Salary Distribution")

    fig_dist, ax_dist = plt.subplots(figsize=(9, 4))

    ax_dist.hist(
        data["Salary"],
        bins=10,
        color="#2563EB",
        edgecolor="white",
        alpha=0.8
    )

    ax_dist.axvline(
        data["Salary"].mean(),
        color="#DC2626",
        linestyle="--",
        label="Mean Salary"
    )

    ax_dist.set_xlabel("Salary")
    ax_dist.set_ylabel("Frequency")
    ax_dist.set_title("Salary Distribution")

    ax_dist.legend()
    ax_dist.grid(axis="y", alpha=0.2)

    fig_dist.tight_layout()

    st.pyplot(fig_dist)
    plt.close(fig_dist)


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
plt.close(fig)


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

    - **Mean Absolute Error (MAE):** Average
      absolute difference between actual and
      predicted salaries.

    - **Mean Squared Error (MSE):** Average
      squared prediction error.

    - **Root Mean Squared Error (RMSE):**
      Prediction error expressed in salary units.
      It penalizes larger errors more heavily.
    """)

    st.write(f"**Mean Squared Error:** {mse:,.2f}")


# Step 4: Visualize Regression Line
st.header("Step 4: Regression Visualization")

# Sort experience values for a clean regression line
X_sorted = X.sort_values(by="YearsExperience")
y_sorted_pred = model.predict(X_sorted)

fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.scatter(
    X_train["YearsExperience"],
    y_train,
    color="#2563EB",
    alpha=0.7,
    label="Training Data"
)

ax2.scatter(
    X_test["YearsExperience"],
    y_test,
    color="#F59E0B",
    alpha=0.8,
    label="Testing Data"
)

ax2.plot(
    X_sorted["YearsExperience"],
    y_sorted_pred,
    color="#DC2626",
    linewidth=2.5,
    label="Regression Line"
)

ax2.set_xlabel("Years of Experience")
ax2.set_ylabel("Salary")
ax2.set_title("Linear Regression - Salary Prediction")

ax2.grid(alpha=0.2)
ax2.legend()

fig2.tight_layout()

st.pyplot(fig2)
plt.close(fig2)


# Actual vs Predicted Salary
st.subheader("🎯 Actual vs Predicted Salary")

fig_actual, ax_actual = plt.subplots(figsize=(8, 5))

ax_actual.scatter(
    y_test,
    y_pred,
    color="#2563EB",
    alpha=0.8,
    edgecolors="black"
)

min_salary = min(y_test.min(), y_pred.min())
max_salary = max(y_test.max(), y_pred.max())

ax_actual.plot(
    [min_salary, max_salary],
    [min_salary, max_salary],
    color="#DC2626",
    linestyle="--",
    label="Perfect Prediction"
)

ax_actual.set_xlabel("Actual Salary")
ax_actual.set_ylabel("Predicted Salary")
ax_actual.set_title("Actual vs Predicted Salary")

ax_actual.grid(alpha=0.2)
ax_actual.legend()

fig_actual.tight_layout()

st.pyplot(fig_actual)
plt.close(fig_actual)

st.caption(
    "Points closer to the diagonal line indicate "
    "more accurate salary predictions."
)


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
plt.close(fig3)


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

# Store prediction request across Streamlit reruns
if st.button("Predict Salary"):

    st.session_state["prediction_requested"] = True

if st.session_state.get("prediction_requested", False):

    prediction_input = pd.DataFrame({
        "YearsExperience": [experience]
    })

    prediction = model.predict(prediction_input)

    predicted_salary = float(prediction[0])

    st.success(
        f"🎯 Predicted Salary: ₹{predicted_salary:,.2f}"
    )

    # Step 5.1: Prediction Uncertainty
    st.subheader("📊 Prediction Uncertainty")

    x_train = X_train["YearsExperience"].to_numpy()

    n = len(x_train)
    x_mean = np.mean(x_train)

    sxx = np.sum(
        (x_train - x_mean) ** 2
    )

    lower_bound = None
    upper_bound = None

    # Calculate 95% prediction interval
    if n > 2 and sxx > 0:

        # Calculate training residuals
        training_predictions = model.predict(X_train)

        training_residuals = (
            y_train.to_numpy() - training_predictions
        )

        # Residual standard error
        residual_std = np.sqrt(
            np.sum(training_residuals ** 2) / (n - 2)
        )

        # Critical t-value
        t_critical = t.ppf(0.975, df=n - 2)

        # Prediction standard error
        prediction_std = residual_std * np.sqrt(
            1 + (1 / n) +
            ((experience - x_mean) ** 2 / sxx)
        )

        margin = t_critical * prediction_std

        lower_bound = predicted_salary - margin
        upper_bound = predicted_salary + margin

        interval1, interval2 = st.columns(2)

        interval1.metric(
            "Lower Estimate",
            f"₹{lower_bound:,.2f}"
        )

        interval2.metric(
            "Upper Estimate",
            f"₹{upper_bound:,.2f}"
        )

        st.info(
            f"95% Prediction Interval: "
            f"₹{lower_bound:,.2f} to "
            f"₹{upper_bound:,.2f}"
        )

        with st.expander(
            "Understand Prediction Uncertainty"
        ):

            st.markdown("""
            - The prediction interval estimates
              uncertainty for an individual salary.

            - Wider intervals indicate greater
              prediction uncertainty.

            - The interval assumes a correctly
              specified linear regression model
              with independent, normally distributed
              errors having constant variance.

            - A 95% prediction interval does not
              guarantee 95% prediction accuracy.
            """)

        if lower_bound < 0:

            st.warning(
                "The statistical interval includes "
                "negative salary values. This indicates "
                "limitations of the linear model."
            )

    else:

        st.warning(
            "Prediction intervals cannot be calculated "
            "because the training data has insufficient "
            "variation or too few observations."
        )

    # Extrapolation Warning
    if (
        experience < x_train.min() or
        experience > x_train.max()
    ):

        st.warning(
            "⚠️ The selected experience is outside "
            "the training data range. "
            "This prediction may be unreliable."
        )

    if predicted_salary < 0:

        st.warning(
            "The model produced a negative salary. "
            "This prediction should not be treated "
            "as a realistic salary estimate."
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
        "DatasetSource": [data_source],
        "YearsExperience": [experience],
        "PredictedSalary": [predicted_salary],
        "LowerPredictionBound": [lower_bound],
        "UpperPredictionBound": [upper_bound],
        "PredictionIntervalLevel": [
            0.95 if lower_bound is not None else None
        ]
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

    if data_source == "Use Sample Dataset":

        st.caption(
            "This prediction is based on synthetic "
            "demonstration data and should not be used "
            "to make real-world salary decisions."
        )
