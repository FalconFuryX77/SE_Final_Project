import pandas as pd
import json
import warnings
import numpy as np

# --- Import all models ---
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.forecasting.theta import ThetaModel # New
from prophet import Prophet                               # New

# --- Imports for LSTM (TensorFlow) ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Suppress warnings from models for cleaner output
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR') # Suppress TensorFlow warnings

# --- 1. LOAD DATA FROM CSV FILES ---
try:
    renewables_df = pd.read_csv("renewablesTotalPowerGeneration.csv")
    non_renewables_df = pd.read_csv("nonRenewablesTotalPowerGeneration.csv")
    top_countries_df = pd.read_csv("top20CountriesPowerGeneration.csv")
    consumption_df = pd.read_csv("Country_Consumption_TWH.csv")
    print("✅ All CSV files loaded successfully.")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find {e.filename}.")
    print("Please make sure all CSV files are in the same folder as this script.")
    exit()

# --- 2. PROCESS AND STRUCTURE DATA (Same as before) ---
renewables_total = renewables_df.iloc[-1]['Contribution (TWh)']
non_renewables_total = non_renewables_df.iloc[-1]['Contribution (TWh)']
total_generation = renewables_total + non_renewables_total
renewable_share = (renewables_total / total_generation) * 100

years_list = consumption_df['Year'].tolist()
country_only_df = consumption_df.drop(columns=['Year'])
country_consumption_dict = country_only_df.to_dict('list')
country_consumption_dict['years'] = years_list

last_year_index = len(years_list) - 1
top_consumer_name = ''
max_consumption = 0
for country, data in country_consumption_dict.items():
    if country != 'years':
        last_year_data = data[last_year_index]
        if pd.notna(last_year_data) and last_year_data > max_consumption:
            max_consumption = last_year_data
            top_consumer_name = country
top_consumer_value = max_consumption

generation_mix_data = {'labels': ['Renewable', 'Non-Renewable'],'values': [renewables_total, non_renewables_total]}
renewable_mix_df = renewables_df[renewables_df['Mode of Generation'] != 'Total']
renewable_mix_data = {'labels': renewable_mix_df['Mode of Generation'].tolist(),'values': renewable_mix_df['Contribution (TWh)'].tolist()}

top_countries_df.rename(columns={'Hydro(TWh)': 'Hydro','Biofuel(TWh)': 'Biofuel','Solar PV (TWh)': 'Solar','Geothermal (TWh)': 'Geothermal'}, inplace=True)
top_countries_df['Country'] = top_countries_df['Country'].replace('USA', 'United States')
top_countries_chart_data = {
    'countries': top_countries_df['Country'].tolist(),
    'sources': {
        'Hydro': top_countries_df['Hydro'].tolist(),
        'Biofuel': top_countries_df['Biofuel'].tolist(),
        'Solar': top_countries_df['Solar'].tolist(),
        'Geothermal': top_countries_df['Geothermal'].tolist()
    }
}

# --- 3. HELPER FUNCTION FOR LSTM ---
def create_lstm_dataset(dataset, time_step=1):
    dataX, dataY = [], []
    # Ensure loop range is valid
    if len(dataset) <= time_step:
        return np.array(dataX), np.array(dataY) # Return empty arrays if not enough data
    for i in range(len(dataset) - time_step):
        a = dataset[i:(i + time_step), 0]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

# --- 4. UPDATED: PERFORM TIME SERIES FORECASTING ---
print("⏳ Running time series analysis for all countries (this may take a few minutes)...")
forecast_data = {}
all_countries = [c for c in country_consumption_dict.keys() if c != 'years']
forecast_steps = 7
last_historical_year = years_list[-1]
forecast_years = [last_historical_year + i for i in range(1, forecast_steps + 1)]

X_history = np.array(years_list).reshape(-1, 1)
X_future = np.array(forecast_years).reshape(-1, 1)

prophet_dates = pd.to_datetime(pd.DataFrame({'year': years_list, 'month': 1, 'day': 1}))
prophet_history_df = pd.DataFrame({'ds': prophet_dates})

for country in all_countries:
    print(f"\n  Processing forecasts for {country}...")
    history = country_consumption_dict[country]
    country_forecasts = {} 

    y_history = np.array(history)
    valid_indices = ~np.isnan(y_history) 
    X_train_sklearn = X_history[valid_indices]   
    y_train_sklearn = y_history[valid_indices]

    # --- Model 1: ARIMA ---
    try:
        model_order = (2, 1, 0)
        model = ARIMA(history, order=model_order) 
        model_fit = model.fit()
        forecast_result = model_fit.forecast(steps=forecast_steps)
        country_forecasts["ARIMA"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()} # Added np.maximum
        print(f"    ✅ ARIMA")
    except Exception as e:
        print(f"    ❌ ARIMA failed: {e}")
        country_forecasts["ARIMA"] = None

    # --- Model 2: Linear Regression ---
    try:
        if len(y_train_sklearn) < 2: raise ValueError("Not enough data points") # Use ValueError
        model = LinearRegression()
        model.fit(X_train_sklearn, y_train_sklearn)
        forecast_result = model.predict(X_future)
        country_forecasts["LinearRegression"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()}
        print(f"    ✅ Linear Regression")
    except Exception as e:
        print(f"    ❌ Linear Regression failed: {e}")
        country_forecasts["LinearRegression"] = None

    # --- Model 3: Exponential Smoothing (Holt's) ---
    try:
        # Check for sufficient non-NaN values for Holt's
        non_nan_history = [x for x in history if pd.notna(x)]
        if len(non_nan_history) < 2: raise ValueError("Not enough non-NaN data points for Holt's")
        model = ExponentialSmoothing(non_nan_history, trend='add', seasonal=None) # Use non-NaN data
        model_fit = model.fit()
        forecast_result = model_fit.forecast(steps=forecast_steps)
        country_forecasts["Holt"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()}
        print(f"    ✅ Holt's Smoothing")
    except Exception as e:
        print(f"    ❌ Holt's Smoothing failed: {e}")
        country_forecasts["Holt"] = None

    # --- Model 4: SARIMAX ---
    try:
        # Check for sufficient non-NaN values for SARIMAX
        non_nan_history = [x for x in history if pd.notna(x)]
        if len(non_nan_history) < 10: raise ValueError("Not enough non-NaN data points for SARIMAX") # SARIMAX needs more data
        model = SARIMAX(non_nan_history, order=(1,1,1), seasonal_order=(1,1,0,5)) # Use non-NaN data
        model_fit = model.fit(disp=False)
        forecast_result = model_fit.forecast(steps=forecast_steps)
        country_forecasts["SARIMAX"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()}
        print(f"    ✅ SARIMAX")
    except Exception as e:
        print(f"    ❌ SARIMAX failed: {e}")
        country_forecasts["SARIMAX"] = None

    # --- Model 5: Prophet ---
    try:
        prophet_df = prophet_history_df.copy()
        prophet_df['y'] = history
        prophet_df = prophet_df.dropna() 

        if len(prophet_df) < 2: raise ValueError("Not enough data points")

        # Suppress Prophet's informational messages
        # Note: Prophet logs cannot be easily suppressed via standard Python logging or warnings
        # You might still see some initial messages
        model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False) 
        model.fit(prophet_df) # verbose=False is not an argument for fit
        
        # Create future dataframe correctly with annual frequency starting after last historical date
        last_date = prophet_df['ds'].max()
        future_dates = pd.date_range(start=last_date + pd.DateOffset(years=1), periods=forecast_steps, freq='AS-JAN') # 'AS-JAN' is Annual Start, January
        future_df = pd.DataFrame({'ds': future_dates})

        forecast_obj = model.predict(future_df)
        
        forecast_result = forecast_obj['yhat'] # Directly use the forecast results
        country_forecasts["Prophet"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()}
        print(f"    ✅ Prophet")
    except Exception as e:
        print(f"    ❌ Prophet failed: {e}")
        country_forecasts["Prophet"] = None

    # --- Model 6: Theta Model ---
    try:
        # Check for sufficient non-NaN values for Theta
        non_nan_history = [x for x in history if pd.notna(x)]
        if len(non_nan_history) < 3: raise ValueError("Not enough non-NaN data points for Theta") # Theta needs at least 3
        model = ThetaModel(np.array(non_nan_history), period=1) # Specify annual data Use non-NaN data
        model_fit = model.fit()
        forecast_result = model_fit.forecast(steps=forecast_steps)
        country_forecasts["Theta"] = {"years": forecast_years, "values": np.maximum(0, forecast_result).tolist()}
        print(f"    ✅ Theta")
    except Exception as e:
        print(f"    ❌ Theta failed: {e}")
        country_forecasts["Theta"] = None

    # --- Model 7: LSTM ---
    try:
        valid_data = y_history[valid_indices].reshape(-1, 1)
        time_step = 5 
        
        if len(valid_data) <= time_step: raise ValueError("Not enough data for LSTM window")
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(valid_data)
        
        X_train_lstm, y_train_lstm = create_lstm_dataset(scaled_data, time_step)
        
        # Need to check if X_train_lstm is empty after create_lstm_dataset
        if X_train_lstm.size == 0: raise ValueError("LSTM dataset creation resulted in empty arrays")

        X_train_lstm = X_train_lstm.reshape(X_train_lstm.shape[0], X_train_lstm.shape[1], 1)
        
        tf.keras.backend.clear_session() # Clear previous model session
        model = Sequential([
            LSTM(50, return_sequences=False, input_shape=(time_step, 1)),
            Dense(1)
        ])
        model.compile(loss='mean_squared_error', optimizer='adam')
        # Use a portion of data for validation to prevent potential overfitting (optional but good practice)
        # model.fit(X_train_lstm, y_train_lstm, epochs=100, batch_size=1, validation_split=0.1, verbose=0) 
        model.fit(X_train_lstm, y_train_lstm, epochs=100, batch_size=1, verbose=0)
        
        temp_input = scaled_data[-time_step:].flatten().tolist()
        lstm_predictions = []

        for i in range(forecast_steps):
            if len(temp_input) < time_step: raise ValueError("Input length became too short during LSTM prediction")
            x_input = np.array(temp_input[-time_step:]).reshape(1, time_step, 1)
            yhat = model.predict(x_input, verbose=0)
            prediction_value = yhat[0][0]
            lstm_predictions.append(prediction_value)
            temp_input.append(prediction_value) # Append the scaled prediction
        
        forecast_result = scaler.inverse_transform(np.array(lstm_predictions).reshape(-1, 1))
        country_forecasts["LSTM"] = {"years": forecast_years, "values": np.maximum(0, forecast_result.flatten()).tolist()}
        print(f"    ✅ LSTM")
        
    except Exception as e:
        print(f"    ❌ LSTM failed: {e}")
        country_forecasts["LSTM"] = None

    forecast_data[country] = country_forecasts

country_consumption_dict['forecasts'] = forecast_data
print("\n✅ Time series forecasting complete.")

# --- 5. CREATE FINAL JSON STRUCTURE ---
final_data = {
    'kpi': {
        'totalGenerationTWh': total_generation,
        'renewableSharePercentage': renewable_share,
        'topConsumer': {'name': top_consumer_name, 'valueTWh': top_consumer_value, 'year': years_list[-1]}
    },
    'charts': {
        'globalGenerationMix': generation_mix_data,
        'globalRenewableMix': renewable_mix_data,
        'topCountriesGeneration': top_countries_chart_data
    },
    'timeSeries': {
        'countryConsumption': country_consumption_dict
    }
}

# --- 6. SAVE TO FILE ---
with open('dashboard_data.json', 'w') as f:
    json.dump(final_data, f, indent=4)

print("\n🚀 Backend processing complete. `dashboard_data.json` has been updated with 7 model forecasts.")