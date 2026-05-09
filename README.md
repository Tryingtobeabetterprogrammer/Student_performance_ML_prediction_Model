# 🎓 Student Performance Predictor

## Problem
We need to predict a student's final marks based on their study hours, attendance percentage, and previous marks.

## Approach
I built and evaluated two machine learning models:
1. **Linear Regression**: A simple regression model to establish a baseline.
2. **Decision Tree Regressor**: A more complex model to capture non-linear relationships.

I used a synthetic dataset of student records, split into training and testing sets (80/20). The models were trained on the training set and evaluated on the test set using Mean Squared Error (MSE).

## Results
Both models were successfully trained and evaluated.
- The **Linear Regression** provides a solid baseline for general trends.
- The **Decision Tree** model was included to see if non-linear relationships improve the prediction.

Visualizations of Actual vs Predicted marks show how well the models perform on unseen data.

## 📸 Screenshots

### Model Performance
![Actual vs Predicted Plot](actual_vs_predicted.png)

### Web Application UI
*(Note: To display the Streamlit app screenshots you shared, save them in this directory as `ui_screenshot_1.png` and `ui_screenshot_2.png`)*

![Dataset and Evaluation](ui_screenshot_1.png)

![Prediction Dashboard](ui_screenshot_2.png)

## 🚀 How to Run the Project

1. Install dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib streamlit
   ```

2. Run the main training script to see console outputs and generate the plot:
   ```bash
   python main.py
   ```

3. Run the interactive UI using Streamlit:
   ```bash
   streamlit run app.py
   ```

## 🎤 Interview Pitch
*“I built a regression model using linear regression to predict student performance based on study hours, attendance, and past marks. I trained and evaluated it using train-test split and mean squared error. Furthermore, I expanded the project by implementing a Decision Tree Regressor for comparison and built a complete interactive web UI using Streamlit to demonstrate the model predictions in real-time.”*
