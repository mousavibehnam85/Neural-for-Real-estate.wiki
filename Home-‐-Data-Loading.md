# A House CSV file is added and it's columns of variables are loaded to X and House prices is estimated based on 16 Elements

#An implementation of a neural network for regression using TensorFlow and Keras. Specifically, it's a feedforward neural network, also known as a multi-layer perceptron (MLP), designed to predict house prices based on various features such as area, bedrooms, location, condition, etc.

    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.models import Sequential
    import pandas as pd
    import numpy as np
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler


    #Load the data
    house_price_data = pd.read_csv('House_Price_Data.csv')
    house_price_data['date'] = house_price_data['date'].str[:6]

    # Create the feature matrix X and target variable y
    X = house_price_data[['Area', 'Bedrooms', 'Location', 'Condition', 'Ybuilt', 'Grade', 'Floors', 'View', 'Waterfront', 'sqft_living', 'yr_renovated', 'sqft_basement', 'sqft_above', 'sqft_living15', 'sqft_lot15', 'date']]
    y = house_price_data['Price']

