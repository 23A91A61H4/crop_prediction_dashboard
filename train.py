import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

def generate_synthetic_data(num_samples=2200):
    np.random.seed(42)
    crops = ['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas',
             'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate',
             'banana', 'mango', 'grapes', 'watermelon', 'muskmelon',
             'apple', 'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee']

    data = []
    # Real crop data has characteristic ranges for each class.
    for _ in range(num_samples):
        crop = np.random.choice(crops)
        if crop == 'rice':
            N = np.random.uniform(60, 100); P = np.random.uniform(35, 60); K = np.random.uniform(35, 45); temp = np.random.uniform(20, 27); hum = np.random.uniform(80, 85); ph = np.random.uniform(5, 7.5); rain = np.random.uniform(180, 300)
        elif crop == 'maize':
            N = np.random.uniform(60, 100); P = np.random.uniform(35, 60); K = np.random.uniform(15, 25); temp = np.random.uniform(18, 25); hum = np.random.uniform(55, 75); ph = np.random.uniform(5.5, 7); rain = np.random.uniform(60, 110)
        elif crop == 'coffee':
            N = np.random.uniform(80, 120); P = np.random.uniform(15, 35); K = np.random.uniform(25, 35); temp = np.random.uniform(23, 28); hum = np.random.uniform(50, 70); ph = np.random.uniform(6, 7.5); rain = np.random.uniform(110, 200)
        elif crop == 'apple':
            N = np.random.uniform(10, 40); P = np.random.uniform(120, 145); K = np.random.uniform(195, 205); temp = np.random.uniform(21, 24); hum = np.random.uniform(90, 95); ph = np.random.uniform(5.5, 6.5); rain = np.random.uniform(100, 125)
        elif crop == 'grapes':
            N = np.random.uniform(10, 40); P = np.random.uniform(120, 145); K = np.random.uniform(195, 205); temp = np.random.uniform(9, 42); hum = np.random.uniform(80, 84); ph = np.random.uniform(5.5, 6.5); rain = np.random.uniform(60, 75)
        elif crop == 'cotton':
            N = np.random.uniform(100, 140); P = np.random.uniform(35, 60); K = np.random.uniform(15, 25); temp = np.random.uniform(22, 26); hum = np.random.uniform(75, 85); ph = np.random.uniform(5.5, 7.5); rain = np.random.uniform(60, 100)
        elif crop == 'jute':
            N = np.random.uniform(60, 100); P = np.random.uniform(35, 60); K = np.random.uniform(35, 45); temp = np.random.uniform(23, 28); hum = np.random.uniform(70, 90); ph = np.random.uniform(6, 7.5); rain = np.random.uniform(150, 200)
        elif crop == 'orange':
            N = np.random.uniform(10, 40); P = np.random.uniform(5, 30); K = np.random.uniform(5, 15); temp = np.random.uniform(10, 35); hum = np.random.uniform(90, 95); ph = np.random.uniform(6, 7.5); rain = np.random.uniform(100, 120)
        else: # generic assignment with random shifts
            idx = crops.index(crop)
            N = np.random.uniform(0, 140)
            P = np.random.uniform(5, 145)
            K = np.random.uniform(5, 205)
            temp = np.random.uniform(8, 45)
            hum = np.random.uniform(14, 100)
            ph = np.random.uniform(3.5, 10)
            rain = np.random.uniform(20, 300)
            
            # small bias based on index to separate classes a bit in other cases
            N = min(140, max(0, N + (idx*2)))
            P = min(145, max(5, P + (idx*2)))
            K = min(205, max(5, K - (idx*1.5)))
            
        data.append([N, P, K, temp, hum, ph, rain, crop])
        
    df = pd.DataFrame(data, columns=['N', 'P', 'K', 'temperature', 'humidity', 'pH', 'rainfall', 'label'])
    return df

def train_model():
    print("Generating synthetic crop dataset...")
    df = generate_synthetic_data(5000)
    
    csv_file = "crop_dataset.csv"
    df.to_csv(csv_file, index=False)
    print(f"Dataset generated and saved to {csv_file}")
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    model.fit(X_train, y_train)
    
    acc = model.score(X_test, y_test)
    print(f"Model trained! Testing accuracy: {acc*100:.2f}%")
    
    joblib.dump(model, 'crop_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("Model and LabelEncoder saved successfully.")

if __name__ == "__main__":
    train_model()