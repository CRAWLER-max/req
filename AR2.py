import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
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

# 4. Train
model = ARIMA(train['Production'], order=(5,1,0)).fit()

# 5. Predict
forecast = model.forecast(len(test))

# 6. Evaluate
print("MSE:", mean_squared_error(test['Production'], forecast))
print("MAE:", mean_absolute_error(test['Production'], forecast))

# 7. Plot
plt.plot(test['Date'], test['Production'], label="Actual")
plt.plot(test['Date'], forecast, '--', label="ARIMA")
plt.legend()
plt.show()
