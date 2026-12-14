
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
st.title('Car Price Prediction App')

model = pickle.load(open(BASE_DIR / 'model.pkl', 'rb'))

X = pd.read_csv(BASE_DIR / 'cleaned_data.csv')


# brand = st.selectbox( 'Brand', X['Brand'].unique())
# model = st.selectbox( 'Model', X['Model'].unique())
# kilometers_driven = st.number_input( 'Kilometers Driven', min_value = X['Kilometers_Driven'].min(), max_value = X['Kilometers_Driven'].max())
# fuel_type = st.selectbox( 'Fuel Type', X['Fuel_Type'].unique())
# transmission = st.selectbox('Transmission',  X['Transmission'].unique())
# owner_type = st.selectbox( 'Owner Type', X['Owner_Type'].unique())
# engine = st.number_input( 'Engine', min_value = X['Engine'].min(), max_value = X['Engine'].max())
# power = st.number_input('Power', min_value = X['Power'].min(), max_value = X['Power'].max())
# seats = st.number_input( 'Seats', min_value = 1, max_value = 10, step = 1)
# location = st.selectbox( 'Location', X['Location'].unique())
# mileage = st.number_input( 'Mileage', min_value = X['Mileage(kmpl)'].min(), max_value = X['Mileage(kmpl)'].max())
# year = st.number_input( 'Year', min_value = 1998, max_value = 2019)
# age = 2022 - year
# model.pkl is a full pipeline (imputation, encoding, scaling, then Ridge), so it
# takes the raw columns. Price is the target, so it is dropped here.
new_data = X.drop(columns=['Price'], errors='ignore').iloc[:1]
# new_data = pd.DataFrame( {
#     'Location': location,
#     'Kilometers_Driven': kilometers_driven,
#     'Fuel_Type': fuel_type,
#     'Transmission': transmission,
#     'Owner_Type': owner_type,
#     'Engine': engine,
#     'Power': power,
#     'Seats': seats,
#     'Brand': brand,
#     'Model': model,
#     'Age': age,
#     'Mileage(kmpl)': mileage
# }, index = [0])

pred = model.predict( new_data )

st.write( 'The predicted price of the car is', pred[0] )
