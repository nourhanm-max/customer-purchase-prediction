
import streamlit as st
import pandas as pd
import joblib

bundle = joblib.load("best_model.joblib")

model = bundle["model"]
features = bundle["features"]
category_options = bundle["category_options"]
target_classes = bundle["target_classes"]


st.title("Customer Purchase Prediction")

st.write(
    "Enter customer information to predict "
    "whether the customer will make a purchase."
)

st.subheader("Customer Information")

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=25
)

gender = st.selectbox(
    "Gender",
    category_options["Gender"]
)

annual_income = st.number_input(
    "Annual Income",
    min_value=0.0,
    value=50000.0
)

number_of_purchases = st.number_input(
    "Number Of Purchases",
    min_value=0,
    value=5
)

product_category = st.selectbox(
    "Product Category",
    category_options["ProductCategory"]
)

time_spent = st.number_input(
    "Time Spent On Website",
    min_value=0.0,
    value=15.5
)

loyalty_program = st.selectbox(
    "Loyalty Program",
    category_options["LoyaltyProgram"]
)

discounts_availed = st.number_input(
    "Discounts Availed",
    min_value=0,
    value=2
)


if st.button("Predict"):

    customer_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "AnnualIncome": annual_income,
        "NumberOfPurchases": number_of_purchases,
        "ProductCategory": product_category,
        "TimeSpentOnWebsite": time_spent,
        "LoyaltyProgram": loyalty_program,
        "DiscountsAvailed": discounts_availed
    }])

    customer_data = customer_data[features]

    prediction = model.predict(customer_data)[0]

    st.subheader("Prediction Result")

    st.write("Predicted Class:", prediction)

    if prediction == 1:
        st.success("The customer is likely to make a purchase.")
    elif prediction == 0:
        st.info("The customer is not likely to make a purchase.")
    else:
        st.write("Prediction completed.")
