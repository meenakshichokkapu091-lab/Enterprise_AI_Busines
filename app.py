import os
import re
import uuid
import json
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb

from datetime import timedelta
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, send_from_directory, flash, jsonify
)
from openai import OpenAI
from werkzeug.utils import secure_filename

from data_cleaning import clean_dataset
from customer_segmentation import segment_customers
from business_recommendations import generate_recommendations


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "enterprise-ai-local-secret-key"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_FOLDER = os.path.join(BASE_DIR, "models")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

ALLOWED_EXTENSIONS = {"csv", "xlsx"}

analysis_store = {}


# --------------------------------------------------
# LOAD ML MODELS
# --------------------------------------------------

sales_model = None
churn_model = None
churn_scaler = None

SALES_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "sales_forecasting.json"
)

CHURN_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "churn_model.pkl"
)

CHURN_SCALER_PATH = os.path.join(
    MODEL_FOLDER, "churn_scaler.pkl"
)


def load_ml_models():

    global sales_model, churn_model, churn_scaler

    # Sales forecasting model
    try:
        if os.path.isfile(SALES_MODEL_PATH):
            model = xgb.XGBRegressor()
            model.load_model(SALES_MODEL_PATH)
            sales_model = model
            print("SUCCESS: Sales forecasting model loaded.")
        else:
            sales_model = None
            print("WARNING: Sales forecasting model file not found.")

    except Exception as error:
        sales_model = None
        print("Sales model loading error:", error)

    # Churn model
    try:
        if os.path.isfile(CHURN_MODEL_PATH):
            churn_model = joblib.load(CHURN_MODEL_PATH)
            print("SUCCESS: Churn model loaded.")
        else:
            churn_model = None
            print("WARNING: Churn model file not found.")

    except Exception as error:
        churn_model = None
        print("Churn model loading error:", error)

    # Churn scaler
    try:
        if os.path.isfile(CHURN_SCALER_PATH):
            churn_scaler = joblib.load(CHURN_SCALER_PATH)
            print("SUCCESS: Churn scaler loaded.")
        else:
            churn_scaler = None
            print("WARNING: Churn scaler file not found.")

    except Exception as error:
        churn_scaler = None
        print("Churn scaler loading error:", error)


load_ml_models()


# --------------------------------------------------
# COLUMN DETECTION
# --------------------------------------------------

COLUMN_ALIASES = {

    "sales": [
        "sales", "revenue", "amount",
        "total sales", "total revenue",
        "purchase amount", "transaction amount",
        "order value", "total amount", "net sales",
        "total price", "selling price",
        "payment amount", "purchase value",
        "sales amount", "sales revenue",
        "sale amount", "price", "grand total",
        "invoice amount", "subtotal",
        "total purchase", "order amount",
        "final amount", "net amount"
    ],

    "profit": [
        "profit", "net profit", "gross profit",
        "earnings", "income", "margin"
    ],

    "customer": [
        "customer id", "customer", "customer name",
        "client id", "client", "client name",
        "user id", "user", "buyer id",
        "buyer name", "consumer id"
    ],

    "date": [
        "order date", "date", "transaction date",
        "purchase date", "sale date", "invoice date",
        "created date", "timestamp", "order timestamp",
        "payment date", "billing date", "purchase timestamp"
    ],

    "order": [
        "order id", "transaction id", "invoice id",
        "purchase id", "bill id", "receipt id",
        "order number", "transaction number"
    ],

    "category": [
        "category", "product category",
        "product", "product name", "item", "item name",
        "department", "product type", "type"
    ],

    "region": [
        "region", "city", "state",
        "country", "location", "area",
        "branch", "territory"
    ]
}


def normalize_name(name):

    name = str(name).strip().lower()
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"\s+", " ", name)

    return name


def find_column(data, column_type):

    aliases = COLUMN_ALIASES.get(column_type, [])

    normalized_aliases = {
        normalize_name(alias) for alias in aliases
    }

    for column in data.columns:
        if normalize_name(column) in normalized_aliases:
            return column

    return None


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def make_json_safe(value):

    if value is None:
        return ""

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, float) and not np.isfinite(value):
        return ""

    if pd.isna(value):
        return ""

    return value


def dataframe_records(dataframe):

    if dataframe is None or dataframe.empty:
        return []

    records = dataframe.to_dict(orient="records")

    return [
        {
            key: make_json_safe(value)
            for key, value in record.items()
        }
        for record in records
    ]


def format_currency(value):

    try:
        return "₹{:,.2f}".format(float(value))
    except (ValueError, TypeError):
        return "Not Available"


def get_numeric_series(data, column):

    values = data[column]

    if (
        values.dtype == "object"
        or pd.api.types.is_string_dtype(values)
    ):
        values = (
            values.astype(str)
            .str.replace(r"[₹$€£,%]", "", regex=True)
            .str.replace(",", "", regex=False)
            .str.strip()
        )

    return pd.to_numeric(
        values, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------
# FLEXIBLE CSV / EXCEL READER
# --------------------------------------------------

def read_uploaded_dataset(file_path, extension):

    if extension == "xlsx":
        return pd.read_excel(file_path)

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]

    separators = [
        ",",
        ";",
        "\t",
        None
    ]

    last_error = None

    for encoding in encodings:

        for separator in separators:

            try:
                data = pd.read_csv(
                    file_path,
                    encoding=encoding,
                    sep=separator,
                    engine="python"
                )

                if data.empty and len(data.columns) == 0:
                    continue

                if len(data.columns) == 1:
                    header = str(data.columns[0])

                    if any(
                        delimiter in header
                        for delimiter in [",", ";", "\t"]
                    ):
                        continue

                print(
                    "CSV loaded:",
                    encoding,
                    separator,
                    data.shape
                )

                return data

            except (
                UnicodeDecodeError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError
            ) as error:

                last_error = error

    raise ValueError(
        f"Unable to read CSV file: {last_error}"
    )


# --------------------------------------------------
# SALES FORECASTING
# --------------------------------------------------

def generate_sales_forecast(data, date_column, value_column):

    if sales_model is None:
        raise ValueError(
            "Sales forecasting model is not loaded. "
            "Check models/sales_forecasting.json."
        )

    if date_column is None or value_column is None:
        raise ValueError(
            "A suitable date and sales column are required."
        )

    working = data[[date_column, value_column]].copy()

    working[date_column] = pd.to_datetime(
        working[date_column], errors="coerce"
    )

    working[value_column] = get_numeric_series(
        working, value_column
    )

    working = working.dropna()

    if working.empty:
        raise ValueError(
            "No valid sales and date records available."
        )

    latest_date = working[date_column].max()

    forecast_dates = [
        latest_date + timedelta(days=day)
        for day in range(1, 31)
    ]

    forecast_input = pd.DataFrame({
        "Day": [date.day for date in forecast_dates],
        "Month": [date.month for date in forecast_dates],
        "Year": [date.year for date in forecast_dates],
        "DayOfWeek": [date.dayofweek for date in forecast_dates]
    })

    predictions = sales_model.predict(forecast_input)
    predictions = np.maximum(predictions, 0)

    labels = [
        date.strftime("%d %b %Y")
        for date in forecast_dates
    ]

    values = [
        round(float(value), 2)
        for value in predictions
    ]

    return labels, values


# --------------------------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------------------------

def generate_customer_segments(data):

    segmented_data = segment_customers(data)

    segment_distribution = (
        segmented_data["segment_name"].value_counts()
    )

    return segmented_data, segment_distribution
