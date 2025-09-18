import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(layout="wide")
st.title(" What Drives the Price of a Car?")

# --- Section 1: Header and Overview ---
col1, col2 = st.columns([1, 2])
with col1:
    st.image("images/kurt.jpeg", caption="Used Car Market", width=300)
with col2:
    st.markdown("""
    ### Overview
    This application explores a dataset of used vehicles from Kaggle.  
    Your goal is to understand what factors affect the price of a used car, and provide actionable insights to a used car dealership.
    """)

st.image("images/crisp.png", caption="CRISP-DM Framework", width=700)

# --- Section 2: Load Data ---
st.header(" Dataset Preview")
df = pd.read_csv("data/vehicles.csv").sample(1000, random_state=42).dropna()
st.dataframe(df.head())

# --- Section 3: Car Image Viewer ---
st.header(" Explore a Car by Name")
df['car_name'] = df['model'].astype(str) + " " + df['model'].astype(str)
selected_car = st.selectbox("Select a car to view image & details:", sorted(df['car_name'].unique()))
car_info = df[df['car_name'] == selected_car].iloc[0]

st.markdown(f"""
**🛠 Make & Model:** {selected_car}  
**📅 Year:** {car_info['year']}  
**📏 Odometer:** {car_info['odometer']}  
**💲 Price:** ${car_info['price']}  
**⚙️ Condition:** {car_info['condition']}  
""")

image_path = f"images/cars/{selected_car.lower().replace(' ', '_')}.png"
try:
    st.image(image_path, caption=selected_car, use_column_width=True)
except:
    st.warning("🚫 No image found for this car. Please add it under `images/cars/`.")

# --- Section 4: EDA ---
st.header(" Exploratory Data Analysis")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Price Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['price'], bins=40, kde=True, ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# --- Section 5: Model Training ---
st.header("Model: Predicting Car Price")

# Encode paint_color if it exists
if 'paint_color' in df.columns:
    df['paint_color_code'] = df['paint_color'].astype('category').cat.codes

X = df[['year', 'odometer']]
if 'paint_color_code' in df.columns:
    X['paint_color_code'] = df['paint_color_code']
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Decision Tree": DecisionTreeRegressor(max_depth=5)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    st.subheader(name)
    st.write(f"R² Score: {r2_score(y_test, y_pred):.2f}")
    st.write(f"MSE: {mean_squared_error(y_test, y_pred):,.0f}")

    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.4)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title(name)
    st.pyplot(fig)

# --- Section 6: Insights ---
st.header(" Insights")
st.markdown("""
-  **Year** and **odometer** are key factors affecting price.
-  Cars with **lower mileage** and **newer models** tend to cost more.
-  **Color**, if available, has minimal impact compared to mechanical factors.
-  **Decision Tree** performs well in capturing nonlinear trends.

> Use these insights to guide inventory decisions and pricing strategy.
""")
