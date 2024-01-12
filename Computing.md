
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Neural Network architecture
    model = tf.keras.Sequential([
    
    tf.keras.layers.Dense(512, activation='relu', input_shape=(X_train.shape[1],)),#input_shape=(X_train.shape[1], trains based on the 3 columns
    tf.keras.layers.Dense(1028, activation='relu'),   
    tf.keras.layers.Dense(1028, activation='relu', input_shape=(X_train.shape[1],)), 
    tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu',input_shape=(X_train.shape[1],)),  # Output layer (regression, so one output neuron)
    tf.keras.layers.Dense(1,input_shape=(X_train.shape[1],))
    ])
    #Relu an activation function that introduces non-linearity to the model by allowing the model to learn complex patterns in the data. 
    #ReLU activation is commonly used and helps the network learn and model more complex relationships within the data.
    #in tf.keras.layers.Dense(64.... first layer there is 64 neurons in one layer each connected to all the inputs







    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')
    #Here are the key features of the Adam optimizer:
    ## Adaptive Learning Rate: Adam adjusts the learning rates for each parameter
    ## Momentum: It utilizes the concept of momentum to help accelerate convergence
    ## Bias Correction: Adam performs bias correction during the initial time steps to correct the estimates of the first and second moments, preventing large moments at first cycles
    ## RELU is for convergence and SELU for self normalizing compared to other neurons

    early_stopping = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)

    # Train the model
    model.fit(X_train, y_train, epochs=500, batch_size=400, verbose=1)

    # Evaluate the model
    mse = model.evaluate(X_test, y_test)
    print(f"Mean Squared Error(SQRT): {np.sqrt(mse)}")

    # Make predictions
    y_pred = model.predict(X_test)

    # Save predictions to a file (optional)
    predictions = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred.flatten()})
    predictions.to_csv('house_price_predictions_nn.csv', index=False)