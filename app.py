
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
