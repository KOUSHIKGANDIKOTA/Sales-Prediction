import pandas as pd
import numpy as np
from keras.models import load_model
from sklearn.preprocessing import StandardScaler
import streamlit as st
import random

# Load the test dataset
X_test = pd.read_csv('mrk0.csv')
X_train=pd.read_csv("train.csv")
# Randomly select an index for demonstration
#i = random.randint(0, 28512)
i=33
print(i)

# Load the pre-trained model
model = load_model("K:\\STUDY\\7TH SEM\\AIML LAB\\AIML Mini-Project\\codes\\dnn.h5")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
# Function to preprocess input and make sales prediction
# Function to preprocess input and make sales prediction
# Function to preprocess input and make sales prediction
def sales_predict(input_values):
    global scaler, model, X_test

    # Convert each input value to the appropriate data type
    converted_values = []
    for value in input_values:
        if value.lower() == 'true':
            converted_values.append(True)
        elif value.lower() == 'false':
            converted_values.append(False)
        elif '.' in value or 'e' in value:
            converted_values.append(float(value))
        else:
            converted_values.append(int(value))
    print("values: ",converted_values)

    # Convert the list to a NumPy array
    input_array = np.array(converted_values, dtype=np.float32)
    print("input: ",input_array)
    input_scaled = scaler.transform(input_array.reshape(1, -1))
    print("Scaled: ",input_scaled)


    # Make prediction using the pre-trained model
    y_test_pred = model.predict(input_scaled.reshape(1, -1))
    print("Predict: ",y_test_pred)

    # Create a DataFrame with id and sales predictions
    predictions_df = pd.DataFrame({'sales': y_test_pred.flatten()})

    # Ensure non-negative sales predictions (clip negative values to 0)
    predictions_df['sales'] = predictions_df['sales'].clip(lower=0)

    # Display the predictions DataFrame
    print(predictions_df)
    return predictions_df['sales'].values[0]



# Function to create the Streamlit web app
def main():
    st.title('Sales Prediction Web App')

    store_nbr=st.text_input('Store_nbr',value=X_test["store_nbr"].values[i])
    onpromotion=st.text_input('onpromotion',value=X_test["onpromotion"].values[i])
    year=st.text_input('year',value=X_test["year"].values[i])
    month=st.text_input('month',value=X_test["month"].values[i])
    dayOfMonth=st.text_input('dayOfMonth',value=X_test["dayOfMonth"].values[i])
    dayOfWeek=st.text_input('dayOfWeek',value=X_test["dayOfWeek"].values[i])
    family_AUTOMOTIVE=st.text_input('family_AUTOMOTIVE',value=X_test["family_AUTOMOTIVE"].values[i])
    family_BABY_CARE=st.text_input('family_BABY CARE',value=X_test["family_BABY CARE"].values[i])
    family_BEAUTY=st.text_input('family_BEAUTY',value=X_test["family_BEAUTY"].values[i])
    family_BEVERAGES=st.text_input('family_BEVERAGES',value=X_test["family_BEVERAGES"].values[i])
    family_BOOKS=st.text_input('family_BOOKS',value=X_test["family_BOOKS"].values[i])
    family_BREADBAKERY=st.text_input('family_BREAD/BAKERY',value=X_test["family_BREAD/BAKERY"].values[i])
    family_CELEBRATION=st.text_input('family_CELEBRATION',value=X_test["family_CELEBRATION"].values[i])
    family_CLEANING=st.text_input('family_CLEANING',value=X_test["family_CLEANING"].values[i])
    family_DAIRY=st.text_input('family_DAIRY',value=X_test["family_DAIRY"].values[i])
    family_DELI=st.text_input('family_DELI',value=X_test["family_DELI"].values[i])
    family_EGGS=st.text_input('family_EGGS',value=X_test["family_EGGS"].values[i])
    family_FROZEN_FOODS=st.text_input('family_FROZEN_FOODS',value=X_test["family_FROZEN FOODS"].values[i])
    family_GROCERY_I=st.text_input('family_GROCERY_I',value=X_test["family_GROCERY I"].values[i])
    family_GROCERY_II=st.text_input('family_GROCERY II',value=X_test["family_GROCERY II"].values[i])
    family_HARDWARE=st.text_input('family_HARDWARE',value=X_test["family_HARDWARE"].values[i])
    family_HOME_AND_KITCHEN_I=st.text_input('family_HOME AND KITCHEN I',value=X_test["family_HOME AND KITCHEN I"].values[i])
    family_HOME_AND_KITCHEN_II=st.text_input('family_HOME AND KITCHEN II',value=X_test["family_HOME AND KITCHEN II"].values[i])
    family_HOME_APPLIANCES=st.text_input('family_HOME APPLIANCES',value=X_test["family_HOME APPLIANCES"].values[i])
    family_HOME_CARE=st.text_input('family_HOME CARE',value=X_test["family_HOME CARE"].values[i])
    family_LADIESWEAR=st.text_input('family_LADIESWEAR',value=X_test["family_LADIESWEAR"].values[i])
    family_LAWN_AND_GARDEN=st.text_input('family_LAWN AND GARDEN',value=X_test["family_LAWN AND GARDEN"].values[i])
    family_LINGERIE=st.text_input('family_LINGERIE',value=X_test["family_LINGERIE"].values[i])
    family_LIQUOR_WINE_BEER=st.text_input('family_LIQUOR,WINE,BEER',value=X_test["family_LIQUOR,WINE,BEER"].values[i])
    family_MAGAZINES=st.text_input('family_MAGAZINES',value=X_test["family_MAGAZINES"].values[i])
    family_MEATS=st.text_input('family_MEATS',value=X_test["family_MEATS"].values[i])
    family_PERSONAL_CARE=st.text_input('family_PERSONAL CARE',value=X_test["family_PERSONAL CARE"].values[i])
    family_PET_SUPPLIES=st.text_input('family_PET SUPPLIES',value=X_test["family_PET SUPPLIES"].values[i])
    family_PLAYERS_AND_ELECTRONICS=st.text_input('family_PLAYERS AND ELECTRONICS',value=X_test["family_PLAYERS AND ELECTRONICS"].values[i])
    family_POULTRY=st.text_input('family_POULTRY',value=X_test["family_POULTRY"].values[i])
    family_PREPARED_FOODS=st.text_input('family_PREPARED FOODS',value=X_test["family_PREPARED FOODS"].values[i])
    family_PRODUCE=st.text_input('family_PRODUCE',value=X_test["family_PRODUCE"].values[i])
    family_SCHOOL_AND_OFFICE_SUPPLIES=st.text_input('family_SCHOOL AND OFFICE SUPPLIES',value=X_test["family_SCHOOL AND OFFICE SUPPLIES"].values[i])
    family_SEAFOOD=st.text_input('family_SEAFOOD',value=X_test["family_SEAFOOD"].values[i])
    dcoilwtico=st.text_input('dcoilwtico',value=X_test["dcoilwtico"].values[i])
    holidayType_Additional=st.text_input('holidayType_Additional',value=X_test["holidayType_Additional"].values[i])
    holidayType_Bridge=st.text_input('holidayType_Bridge',value=X_test["holidayType_Bridge"].values[i])
    holidayType_Event=st.text_input('holidayType_Event',value=X_test["holidayType_Event"].values[i])
    holidayType_Holiday=st.text_input('holidayType_Holiday',value=X_test["holidayType_Holiday"].values[i])
    holidayType_Transfer=st.text_input('holidayType_Transfer',value=X_test["holidayType_Transfer"].values[i])
    holidayType_Work_Day=st.text_input('holidayType_Work Day',value=X_test["holidayType_Work Day"].values[i])
    holidayLocale_Local=st.text_input('holidayLocale_Local',value=X_test["holidayLocale_Local"].values[i])
    holidayLocale_National=st.text_input('holidayLocale_National',value=X_test["holidayLocale_National"].values[i])
    holidayLocale_Regional=st.text_input('holidayLocale_Regional',value=X_test["holidayLocale_Regional"].values[i])
    holidayTransferred_False=st.text_input('holidayTransferred_False',value=X_test["holidayTransferred_False"].values[i])
    holidayTransferred_True=st.text_input('holidayTransferred_True',value=X_test["holidayTransferred_True"].values[i])

    # When the button is clicked, call the sales_predict function with the provided input values
    if st.button('Sales Predict'):
        input_values = [store_nbr, onpromotion, year, month, dayOfMonth, dayOfWeek,
                        family_AUTOMOTIVE, family_BABY_CARE, family_BEAUTY,
                        family_BEVERAGES, family_BOOKS, family_BREADBAKERY,
                        family_CELEBRATION, family_CLEANING, family_DAIRY, family_DELI,
                        family_EGGS, family_FROZEN_FOODS, family_GROCERY_I,
                        family_GROCERY_II, family_HARDWARE, family_HOME_AND_KITCHEN_I,
                        family_HOME_AND_KITCHEN_II, family_HOME_APPLIANCES,
                        family_HOME_CARE, family_LADIESWEAR, family_LAWN_AND_GARDEN,
                        family_LINGERIE, family_LIQUOR_WINE_BEER, family_MAGAZINES,
                        family_MEATS, family_PERSONAL_CARE, family_PET_SUPPLIES,
                        family_PLAYERS_AND_ELECTRONICS, family_POULTRY,
                        family_PREPARED_FOODS, family_PRODUCE,
                        family_SCHOOL_AND_OFFICE_SUPPLIES, family_SEAFOOD, dcoilwtico,
                        holidayType_Additional, holidayType_Bridge, holidayType_Event,
                        holidayType_Holiday, holidayType_Transfer, holidayType_Work_Day,
                        holidayLocale_Local, holidayLocale_National,
                        holidayLocale_Regional, holidayTransferred_False,
                        holidayTransferred_True]
        prediction = sales_predict(input_values)
        st.success(f"Predicted Sales: {prediction}")

# Run the Streamlit web app
if __name__ == '__main__':
    main()
