import streamlit as st
import pandas as pd
import plotly.express as px

st.title("🧍‍♂️ Customer Segmentation Dashboard")
st.write("Visualize customers based on Income and Spending Score")

data = pd.read_csv(r"C:\Projects\task-1\Mall_Customers.csv")

fig = px.scatter(data, x='Annual Income (k$)', y='Spending Score (1-100)',
                 color='Gender', hover_data=['Age'])
st.plotly_chart(fig)
