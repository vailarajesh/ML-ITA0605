import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
iris = load_iris()

X = iris.data
Y = iris.target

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

# CBR Classification function
def cbr_predict(sample):
    distances = np.sqrt(np.sum((X_train - sample) ** 2, axis=1))

    nearest_indices = np.argsort(distances)[:k]

    nearest_classes = Y_train[nearest_indices]

    classes, counts = np.unique(
        nearest_classes, return_counts=True
    )

    return classes[np.argmax(counts)]

# Predict
Y_pred = np.array([
    cbr_predict(sample) for sample in X_test
])

# Accuracy
print("Accuracy:", accuracy_score(Y_test, Y_pred))

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(Y_test, Y_pred))

# Classification Report
print(classification_report(Y_test, Y_pred))

# Test a new sample
sample = [[5.1, 3.5, 1.4, 0.2]]

sample = scaler.transform(sample)

prediction = cbr_predict(sample[0])

print("Predicted Class:", iris.target_names[prediction])