import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset
data = load_diabetes()

X = data.data
Y = data.target

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Standardize data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Number of nearest cases
k = 3

# CBR Regression function
def cbr_predict(sample):
    distances = np.sqrt(np.sum((X_train - sample) ** 2, axis=1))

    nearest_indices = np.argsort(distances)[:k]

    nearest_values = Y_train[nearest_indices]

    return np.mean(nearest_values)

# Predict
Y_pred = np.array([
    cbr_predict(sample) for sample in X_test
])

# Evaluation
print("MSE:", mean_squared_error(Y_test, Y_pred))
print("MAE:", mean_absolute_error(Y_test, Y_pred))
print("R2 Score:", r2_score(Y_test, Y_pred))

# Test a new sample
sample = [X_test[0]]

prediction = cbr_predict(sample[0])

print("Actual Value:", Y_test[0])
print("Predicted Value:", prediction)