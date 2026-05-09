import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

st.title("🎓 Student Performance Predictor")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

try:
    df = load_data()
    
    st.header("1. Dataset Overview")
    st.write(df.head())

    # Split Data
    X = df[['Hours', 'Attendance', 'PreviousMarks']]
    y = df['FinalMarks']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Models
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_mse = mean_squared_error(y_test, lr_pred)

    dt_model = DecisionTreeRegressor(random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_mse = mean_squared_error(y_test, dt_pred)

    st.header("2. Model Evaluation")
    col1, col2 = st.columns(2)
    col1.metric("Linear Regression MSE", f"{lr_mse:.2f}")
    col2.metric("Decision Tree MSE", f"{dt_mse:.2f}")

    st.header("3. Make a Prediction")
    st.write("Adjust the sliders below to see how study habits affect predicted marks.")
    
    col3, col4, col5 = st.columns(3)
    with col3:
        hours = st.slider("Study Hours", 0, 10, 5)
    with col4:
        attendance = st.slider("Attendance (%)", 0, 100, 80)
    with col5:
        prev_marks = st.slider("Previous Marks", 0, 100, 70)

    input_data = pd.DataFrame({'Hours': [hours], 'Attendance': [attendance], 'PreviousMarks': [prev_marks]})

    if st.button("Predict Final Marks", type="primary"):
        lr_result = lr_model.predict(input_data)[0]
        dt_result = dt_model.predict(input_data)[0]
        
        st.success(f"📈 Predicted Final Marks (Linear Regression): **{lr_result:.2f}**")
        st.info(f"🌳 Predicted Final Marks (Decision Tree): **{dt_result:.2f}**")

    st.header("4. Actual vs Predicted Visualization")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].scatter(y_test, lr_pred, color='blue', alpha=0.6)
    ax[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    ax[0].set_xlabel("Actual Marks")
    ax[0].set_ylabel("Predicted Marks")
    ax[0].set_title("Linear Regression")

    ax[1].scatter(y_test, dt_pred, color='green', alpha=0.6)
    ax[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    ax[1].set_xlabel("Actual Marks")
    ax[1].set_ylabel("Predicted Marks")
    ax[1].set_title("Decision Tree")

    st.pyplot(fig)

except FileNotFoundError:
    st.error("Dataset 'student_data.csv' not found. Please create it first.")
