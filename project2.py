# Artificial Intelligence Project 2
# Data Classification Using AI
# DecodeLabs - Industrial Training Kit

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# Step 1: Load the Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Loaded Successfully!")
print("Total Samples:", X.shape[0])
print("Total Features:", X.shape[1])
print("Classes:", iris.target_names)

# Step 2: Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Step 3: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

# Step 4: Apply K-Nearest Neighbors Algorithm
model = KNeighborsClassifier(n_neighbors=5)

# Step 5: Train the Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Step 6: Make Predictions
y_pred = model.predict(X_test)

print("\nPredictions:", y_pred)

# Step 7: Evaluate Model Performance
accuracy = accuracy_score(y_test, y_pred)
precision_report = classification_report(
    y_test, y_pred,
    target_names=iris.target_names
)
f1 = f1_score(y_test, y_pred, average='macro')

print("\n------ MODEL EVALUATION ------")
print("Accuracy:", accuracy * 100, "%")
print("\nClassification Report:\n", precision_report)
print("Macro F1 Score:", f1)

# Step 8: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n", cm)

# Visualize Confusion Matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix - KNN Classification")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

# Step 9: Predict New Flower Data
new_flower = [[5.1, 3.5, 1.4, 0.2]]

new_flower_scaled = scaler.transform(new_flower)

prediction = model.predict(new_flower_scaled)

print("\n------ NEW FLOWER PREDICTION ------")
print("Predicted Flower:", iris.target_names[prediction[0]])