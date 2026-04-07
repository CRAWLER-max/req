# Load libraries
library(lubridate)
library(forecast)

# Load dataset
electricity_data <- read.csv("C:/Users/viraj/.cache/kagglehub/datasets/kandij/electric-production/versions/1/Electric_Production.csv")

# Convert DATE column
electricity_data$DATE <- as.Date(electricity_data$DATE, format = "%Y-%m-%d")

# Check structure
str(electricity_data)

# Create time series
ts_data <- ts(electricity_data$Value, frequency = 365)

# ARIMA parameters
order_p <- 1
order_d <- 1
order_q <- 1

# Fit model
arima_model <- arima(ts_data, order = c(order_p, order_d, order_q))

# Forecast next 20 days
forecast_values <- forecast(arima_model, h = 20)

# Print results
print(forecast_values)

# Plot
plot(forecast_values, main = "Value Forecast", xlab = "Time", ylab = "Value")



#AUTO ARIMA IN R 
library(forecast)

data <- read.csv("your_file_path.csv")

ts_data <- ts(data$Value, frequency = 365)

model <- auto.arima(ts_data)

forecast(model, h = 20)
