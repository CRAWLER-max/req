import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load
data = pd.read_csv("file.csv", parse_dates=['Datetime'])

# 2. Preprocess
data = data[['Datetime','AEP_MW']]
data.columns = ['Date','Production']
data = data.resample('D', on='Date').mean().dropna()

# 3. Split
train = data[:int(len(data)*0.8)]
test = data[int(len(data)*0.8):]

# 4. Create time index
X_train = np.arange(len(train)).reshape(-1,1)
X_test = np.arange(len(train), len(train)+len(test)).reshape(-1,1)

# 5. Train
model = LinearRegression()
model.fit(X_train, train['Production'])

# 6. Predict
pred = model.predict(X_test)

# 7. Evaluate
print("MSE:", mean_squared_error(test['Production'], pred))
print("MAE:", mean_absolute_error(test['Production'], pred))

# 8. Plot
plt.plot(test['Date'], test['Production'], label="Actual")
plt.plot(test['Date'], pred, '--', label="Linear")
plt.legend()
plt.show()
