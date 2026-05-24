# Public Transportation Demand Forecasting System

A complete machine learning web application that forecasts public transportation demand during peak hours. Built with Python, Flask, SARIMA, and Bootstrap, this system predicts hourly passenger demand to help optimize transport resource allocation and reduce overcrowding.

## 🌟 Features

- **Time-Series Forecasting**: Uses the SARIMA (Seasonal AutoRegressive Integrated Moving Average) model to predict passenger demand.
- **Modern Dashboard UI**: A dark-themed, glassmorphism-inspired responsive interface built with Bootstrap 5 and custom CSS.
- **Interactive Visualizations**: Beautiful, dynamic charts powered by Plotly showing historical data, seasonality trends, and 24-hour forecasts.
- **Live Predictions**: Users can select future dates/times to instantly predict passenger volume and determine if the demand will be Low, Medium, or Peak.
- **Model Evaluation Metrics**: Real-time display of model accuracy including MAE, RMSE, and MAPE.
- **Synthetic Data Generation**: Includes a script to generate a highly realistic 20,000+ row dataset with peak hour spikes and weekly seasonality.

## 🛠️ Technology Stack

- **Backend / ML**: Python, Flask, Pandas, NumPy, Statsmodels (SARIMAX), Scikit-learn
- **Frontend**: HTML5, CSS3, Bootstrap 5, Javascript
- **Visualizations**: Plotly (Python & JS)

## 📂 Project Structure

```
transport-demand-forecasting/
│
├── app.py                   # Main Flask application
├── model.py                 # SARIMA model training and prediction logic
├── generate_dataset.py      # Script to generate synthetic transportation data
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
│
├── dataset/
│   └── transport_data.csv   # The generated/uploaded dataset
│
├── templates/
│   ├── index.html           # Main dashboard template
│   └── error.html           # Error page
│
└── static/
    ├── css/
    │   └── style.css        # Custom UI styling
    └── js/
        └── main.js          # Frontend interactivity and API calls
```

## 🚀 Installation & Setup

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd transport-demand-forecasting
   ```

2. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate the Dataset**:
   Run the data generation script to create the `dataset/transport_data.csv` file (20,000 rows).
   ```bash
   python generate_dataset.py
   ```

4. **Run the Application**:
   Start the Flask server.
   ```bash
   python app.py
   ```
   *Note: On the first run, the app will train the SARIMA model and generate the evaluation metrics. This may take a moment.*

5. **Open the Dashboard**:
   Open your browser and navigate to `http://127.0.0.1:5000/`.

## 📸 Screenshots

*(Add screenshots of your working dashboard here before submitting your portfolio)*

## 🔮 Future Improvements

- Add support for multiple transit routes instead of an aggregate demand.
- Implement an LSTM (Long Short-Term Memory) neural network to compare accuracy against SARIMA.
- Add an upload functionality in the UI to allow users to upload new custom CSV files.
- Integrate real-time weather APIs as exogenous variables (SARIMAX) to improve prediction accuracy during adverse weather conditions.
