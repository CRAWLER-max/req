import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load data
data = pd.read_csv("heart.csv")

# 2. (Optional) if target is yes/no → convert
# data['target'] = data['target'].map({'yes':1, 'no':0})

# 3. Split features & target
X = data.drop('target', axis=1)
y = data['target']

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# 5. Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Build ANN model
model = Sequential()
model.add(Dense(16, activation='relu', input_dim=X_train.shape[1]))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# 7. Compile
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 8. Train
history = model.fit(X_train, y_train, epochs=10, batch_size=32)

# 9. Evaluate
train_acc = model.evaluate(X_train, y_train)[1]
test_acc = model.evaluate(X_test, y_test)[1]

print("Train Accuracy:", train_acc)
print("Test Accuracy:", test_acc)

# 10. Plot loss
plt.plot(history.history['loss'])
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()
