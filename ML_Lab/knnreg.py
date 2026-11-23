from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset
data = load_diabetes()

X = data.data
Y = data.target

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create KNN Regression model
k = 3

model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=k)
)

# Train
model.fit(X_train, Y_train)

# Predict
Y_pred = model.predict(X_test)

# Evaluation
print("K =", k)
print("MSE:", mean_squared_error(Y_test, Y_pred))
print("MAE:", mean_absolute_error(Y_test, Y_pred))
print("R2 Score:", r2_score(Y_test, Y_pred))

# Test a new sample
sample = [X_test[0]]

prediction = model.predict(sample)

print("Actual Value:", Y_test[0])
print("Predicted Value:", prediction[0])