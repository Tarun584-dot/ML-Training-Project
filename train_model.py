import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("cleaned_df.csv")

# Features and target
X = df[['encoded_loc', 'total_sqft', 'bath', 'bhk']]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Save model
with open("RFmodel.pkl", "wb") as f:
    pickle.dump(rf_model, f)

print("✅ RFmodel.pkl created successfully!")