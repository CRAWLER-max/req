import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load
data = pd.read_csv("file.csv", parse_dates=['Datetime'])

# 2. Preprocess
data = data[['Datetime','AEP_MW']]
data.columns = ['Date','Production']
data = data.resample('D', on='Date').mean().dropna()

# 3. Create lag features
data['lag1'] = data['Production'].shift(1)
data['lag2'] = data['Production'].shift(2)
data['lag3'] = data['Production'].shift(3)
data.dropna(inplace=True)

# 4. Split
train = data[:int(len(data)*0.8)]
test = data[int(len(data)*0.8):]

X_train = train[['lag1','lag2','lag3']]
y_train = train['Production']
X_test = test[['lag1','lag2','lag3']]
y_test = test['Production']

# 5. Train
model = RandomForestRegressor()
model.fit(X_train, y_train)

# 6. Predict
pred = model.predict(X_test)

# 7. Evaluate
print("MSE:", mean_squared_error(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))

# 8. Plot
plt.plot(test['Date'], y_test, label="Actual")
plt.plot(test['Date'], pred, '--', label="RF")
plt.legend()
plt.show()
