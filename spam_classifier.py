import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def run_inference_tf():
    # 1. Input layer values
    # free: 1, win: 0, offer: 1
    X = np.array([[1.0, 0.0, 1.0]]) # Keras expects batch dimension
    
    # 2. Weights and Biases
    # Hidden Layer Weights (3 inputs, 2 neurons)
    W1 = np.array([
        [0.5, 0.4],
        [-0.2, 0.1],
        [0.3, -0.5]
    ])
    b1 = np.zeros(2) # Assuming zero bias
    
    # Output Layer Weights (2 hidden neurons, 1 output)
    W2 = np.array([
        [0.7],
        [0.2]
    ])
    b2 = np.zeros(1) # Assuming zero bias
    
    # 3. Build Model
    model = models.Sequential([
        layers.Input(shape=(3,)),
        layers.Dense(2, activation='relu', name='hidden_layer'),
        layers.Dense(1, activation='sigmoid', name='output_layer')
    ])
    
    # 4. Set weights manually
    hidden_layer = model.get_layer('hidden_layer')
    hidden_layer.set_weights([W1, b1])
    
    output_layer = model.get_layer('output_layer')
    output_layer.set_weights([W2, b2])
    
    # 5. Forward Pass
    prediction = model.predict(X, verbose=0)
    spam_probability = prediction[0][0]
    
    # --- Results ---
    print("--- Spam Classification (TensorFlow) ---")
    print(f"Input Features:             {X[0]}")
    print(f"Final Spam Probability:     {spam_probability:.6f}")
    
    return spam_probability

if __name__ == "__main__":
    # Disable TensorFlow logging for cleaner output
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    
    try:
        run_inference_tf()
    except ImportError:
        print("Error: TensorFlow is not installed. Please use a Python version <= 3.12")
