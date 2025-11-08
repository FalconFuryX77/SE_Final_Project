# EcoVision - Global Energy Dashboard

This project is a predictive energy dashboard that analyzes global energy consumption trends. It consists of two main parts:

1.  **Backend (`analysis.py`):** A Python script that reads multiple raw CSV data files, processes them, runs 7 different forecasting models (ARIMA, Prophet, LSTM, etc.), and outputs a single `dashboard_data.json` file.
2.  **Frontend (`index.html`):** A single HTML/JavaScript file that loads the `dashboard_data.json` file and visualizes all the data and model forecasts in an interactive dashboard using Chart.js.

## 📁 Project Structure

Your project folder should contain the following files:

```
/Your-Project-Folder
├── analysis.py
├── index.html
├── requirements.txt
├── renewablesTotalPowerGeneration.csv
├── nonRenewablesTotalPowerGeneration.csv
├── top20CountriesPowerGeneration.csv
└── Country_Consumption_TWH.csv
```

-----

## 🚀 How to Run This Project

Follow these steps in order to get the project running.

### Step 1: Prepare Your Environment

Before you begin, you need Python and `pip` installed on your machine.

1.  **Create `requirements.txt`:**
    Create a file named `requirements.txt` in your project folder and paste the following 6 lines into it:

    ```
    pandas
    numpy
    statsmodels
    scikit-learn
    prophet
    tensorflow
    ```

2.  **Create a Virtual Environment:**
    Open your terminal in the project folder and run this command to create a virtual environment:

    ```bash
    python -m venv venv
    ```

3.  **Activate the Environment:**

      * **On Windows:**
        ```bash
        .\venv\Scripts\activate
        ```
      * **On macOS/Linux:**
        ```bash
        source venv/bin/activate
        ```

4.  **Install All Libraries:**
    With your virtual environment active, run this command to install all the necessary libraries from your `requirements.txt` file:

    ```bash
    pip install -r requirements.txt
    ```

-----

### Step 2: Run the Backend Script

Now you need to generate the data for the dashboard.

1.  **Run the script:**
    In the same terminal (with your virtual environment still active), run the Python analysis script:

    ```bash
    python analysis.py
    ```

2.  **Wait for it to finish:**
    This script will take a few minutes to run because it is training 7 different models for every country. You will see a lot of console output, including `✅ ARIMA`, `✅ Prophet`, `✅ LSTM`, etc., for each country.

3.  **Confirm Output:**
    The script is finished when you see the final message:
    `🚀 Backend processing complete. dashboard_data.json has been updated...`

    You will now see a new file, **`dashboard_data.json`**, in your project folder.

-----

### Step 3: Run the Frontend Dashboard

You must use a local web server to view the `index.html` file. **You cannot just double-click the file**, as browsers will block the data request (CORS error).

1.  **Start the Server:**
    In the same terminal, run this simple command to start a web server in your current folder:

    ```bash
    python -m http.server 8000
    ```

2.  **View the Dashboard:**
    Open your web browser (like Chrome, Firefox, or Edge) and go to this address:

    **`http://localhost:8000`**

    The EcoVision dashboard will load, and you can now interact with all the charts and model forecasts.