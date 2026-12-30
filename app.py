
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. LOAD MODEL AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Models" / "house_price_model.pkl"

CONFIG_PATH = BASE_DIR / "dashboard_config.json"

DATASET_PATH = BASE_DIR / "Dataset" / "house_prices.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


model = load_model()
config = load_config()


# ============================================================
# 3. CUSTOM CSS AND DASHBOARD DESIGN
# ============================================================

st.html("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap'
);


/* MAIN PAGE */

.stApp {
    background: #F4F7FB;
    font-family: 'DM Sans', sans-serif;
    color: #17324D;
}

.block-container {
    max-width: 1450px;
    padding: 0.4rem 1.2rem 0.2rem 1.2rem;
}

header[data-testid="stHeader"] {
    height: 0.4rem;
    background: transparent;
}

#MainMenu,
footer {
    visibility: hidden;
}


/* ==========================================================
   TOP HOUSE IMAGE BANNER
========================================================== */

.hero {
    background-image:
    linear-gradient(
        90deg,
        rgba(12,32,52,0.82),
        rgba(12,32,52,0.18)
    ),
    url(
    "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?w=1800"
    );

    background-size: cover;
    background-position: center 52%;
    background-repeat: no-repeat;
    height: 125px;
    padding: 20px 30px;
    border-radius: 12px;
    margin-bottom: 8px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    overflow: hidden;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 29px !important;
    font-weight: 700;
    margin: 0 0 7px 0;
}

.hero p {
    color: #FFFFFF !important;
    font-size: 13px !important;
    line-height: 1.4;
    margin: 0;
}


/* SECTION HEADINGS */

.section-title {
    color: #17324D;
    font-size: 17px;
    font-weight: 700;
    margin: 7px 0 7px 0;
}


/* PROJECT OVERVIEW CARDS */

.metric-card {
    background: #FFFFFF;
    padding: 7px 13px;
    border-radius: 8px;
    border: 1px solid #E1E8F0;
    min-height: 53px;
}

.metric-label {
    color: #65768A;
    font-size: 9px;
    font-weight: 600;
}

.metric-value {
    color: #17324D;
    font-size: 19px;
    font-weight: 700;
    margin-top: 2px;
}


/* PROPERTY FORM */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 10px;
    padding: 7px;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.2rem;
}


/* ==========================================================
   DROPDOWN SELECTED VALUE TEXT - BLACK
========================================================== */

/* Dropdown background */

div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #C9D5E2 !important;
    border-radius: 7px !important;
    min-height: 30px;
}


/* Selected dropdown value */

div[data-testid="stSelectbox"] [data-baseweb="select"] span,
div[data-testid="stSelectbox"] [data-baseweb="select"] div,
div[data-testid="stSelectbox"] [data-baseweb="select"] input {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;

    visibility: visible !important;
}


/* Specifically target selected value */

div[data-testid="stSelectbox"]
[data-baseweb="select"]
[class*="singleValue"] {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;

    font-size: 13px !important;
}


/* Selected value and nested text */

div[data-testid="stSelectbox"]
[data-baseweb="select"]
[class*="singleValue"] * {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;
}


/* Value container */

div[data-testid="stSelectbox"]
[data-baseweb="select"]
[class*="valueContainer"] {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;
}


/* Dropdown input */

div[data-testid="stSelectbox"]
[data-baseweb="select"] input {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    caret-color: #000000 !important;
}


/* Dropdown arrow */

div[data-testid="stSelectbox"] svg {

    fill: #17324D !important;

    color: #17324D !important;
}


/* ==========================================================
   DROPDOWN OPTIONS - BLACK TEXT
========================================================== */

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}


/* All dropdown options */

div[data-baseweb="popover"] [role="option"],
div[data-baseweb="menu"] [role="option"] {

    background-color: #FFFFFF !important;

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;

    font-size: 13px !important;
}


/* Nested option text */

div[data-baseweb="popover"] [role="option"] *,
div[data-baseweb="menu"] [role="option"] * {

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;
}


/* Dropdown hover */

div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="menu"] [role="option"]:hover {

    background-color: #EAF1F8 !important;

    color: #000000 !important;
}


/* ==========================================================
   NUMBER INPUTS - BLACK TEXT
========================================================== */

div[data-testid="stNumberInput"] input {

    background-color: #FFFFFF !important;

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;

    opacity: 1 !important;

    font-size: 13px !important;

    min-height: 30px;

    border-radius: 7px;
}


/* PLUS AND MINUS BUTTONS */

div[data-testid="stNumberInput"] button {

    background-color: #EAF1F8 !important;

    color: #000000 !important;

    border: 1px solid #C9D5E2 !important;

    border-radius: 5px !important;

    min-height: 30px;
}

div[data-testid="stNumberInput"] button:hover {

    background-color: #D49A48 !important;

    color: #FFFFFF !important;

    border-color: #D49A48 !important;
}

div[data-testid="stNumberInput"] button svg {

    fill: #000000 !important;

    color: #000000 !important;
}

div[data-testid="stNumberInput"] button:hover svg {

    fill: #FFFFFF !important;
}


/* OTHER TEXT INPUTS */

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {

    background-color: #FFFFFF !important;

    color: #000000 !important;

    -webkit-text-fill-color: #000000 !important;
}


/* ALL INPUT LABELS */

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stTextArea"] label {

    color: #000000 !important;

    font-size: 11px !important;

    font-weight: 600 !important;
}


/* INPUT PLACEHOLDERS */

input::placeholder,
textarea::placeholder {

    color: #666666 !important;

    opacity: 1 !important;
}


/* FORM HEADING */

div[data-testid="stVerticalBlockBorderWrapper"] h3 {

    color: #17324D;

    font-size: 16px;

    margin: 0 0 4px 0;
}


/* ==========================================================
   PREDICTION RESULT CARD
========================================================== */

.result-card {

    background: linear-gradient(
        135deg,
        #102B46,
        #1C4568
    );

    color: #FFFFFF;

    padding: 21px;

    border-radius: 11px;

    min-height: 170px;

    box-shadow: 0 5px 15px rgba(16,43,70,0.12);
}

.result-card h3 {

    color: #FFFFFF !important;

    font-size: 18px;
}

.result-price {

    color: #F3C36B !important;

    font-size: 30px;

    font-weight: 700;

    margin: 12px 0;
}

.result-note {

    color: #E0E9F2 !important;

    font-size: 12px;

    line-height: 1.6;
}


/* ==========================================================
   PROJECT INFORMATION CARD
========================================================== */

.project-info {

    background: #FFFFFF;

    border: 1px solid #E1E8F0;

    border-left: 4px solid #D49A48;

    border-radius: 9px;

    padding: 12px 16px;

    margin-top: 10px;
}

.project-info h4 {

    color: #17324D;

    font-size: 14px;

    font-weight: 700;

    margin: 0 0 5px 0;
}

.project-info p {

    color: #52657A;

    font-size: 11px;

    line-height: 1.5;

    margin: 0;
}


/* ==========================================================
   PREDICTION BUTTON
========================================================== */

.stButton > button {

    background: #D49A48 !important;

    color: #FFFFFF !important;

    border: none !important;

    border-radius: 7px;

    font-weight: 700;

    font-size: 12px;

    min-height: 35px;

    width: 100%;
}

.stButton > button:hover {

    background: #B87C2E !important;

    color: #FFFFFF !important;
}


/* REDUCE UNNECESSARY SPACING */

hr {

    margin: 4px 0 !important;

    border-color: #E1E8F0 !important;
}

</style>
""")


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

# Format predicted property price.
def format_price(value):

    value = float(value)

    if value >= 10000000:

        return f"₹ {value / 10000000:.2f} Crore"

    elif value >= 100000:

        return f"₹ {value / 100000:.2f} Lakh"

    else:

        return f"₹ {value:,.0f}"


# Create project overview metric cards.
def metric_card(label, value):

    st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                {label}
            </div>

            <div class="metric-value">
                {value}
            </div>

        </div>
    """)


# ============================================================
# 5. HEADER / HOUSE IMAGE BANNER
# ============================================================

st.html("""
    <div class="hero">

        <h1>
            Find Your Perfect Property Value
        </h1>

        <p>
            Smart Indian House Price Prediction with Machine Learning.
        </p>

    </div>
""")


# ============================================================
# 6. PROJECT OVERVIEW
# ============================================================

st.html("""
    <div class="section-title">
        Project Overview
    </div>
""")

metric1, metric2, metric3 = st.columns(3)

with metric1:

    metric_card(
        "DATASET RECORDS",
        f"{config.get('dataset_records', 0):,}"
    )

with metric2:

    metric_card(
        "PROPERTY LOCATIONS",
        str(config.get("total_locations", 0))
    )

with metric3:

    metric_card(
        "MODEL R² SCORE",
        f"{config.get('r2_score', 0) * 100:.2f}%"
    )


# ============================================================
# 7. PROPERTY PRICE ESTIMATOR
# ============================================================

st.html("""
    <div class="section-title">
        Property Price Estimator
    </div>
""")

left, right = st.columns(
    [1.2, 1],
    gap="medium"
)


# ============================================================
# 8. PROPERTY INPUT FORM
# ============================================================

with left:

    with st.container(border=True):

        st.subheader("Enter Property Details")

        property_data = {}


        # ----------------------------------------------------
        # LOCATION DROPDOWN
        # ----------------------------------------------------

        available_locations = config.get(
            "locations",
            []
        )

        if not available_locations:

            available_locations = config.get(
                "categorical_options",
                {}
            ).get(
                "location",
                []
            )

        # Load locations from dataset if required.
        if not available_locations and DATASET_PATH.exists():

            try:

                location_data = pd.read_csv(
                    DATASET_PATH,
                    usecols=["location"]
                )

                available_locations = sorted(
                    location_data["location"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

            except Exception:

                available_locations = []

        # Remove duplicate and empty locations.
        available_locations = list(
            dict.fromkeys(
                str(item)
                for item in available_locations
                if str(item).strip()
            )
        )

        if not available_locations:

            available_locations = ["Unknown"]

        # Display location dropdown.
        selected_location = st.selectbox(
            "Property Location",
            options=available_locations,
            index=0,
            key="property_location",
            format_func=lambda x: str(x),
            help="Select your property location."
        )

        property_data["location"] = selected_location


        # ----------------------------------------------------
        # GET REMAINING FEATURES
        # ----------------------------------------------------

        remaining_features = [

            feature

            for feature in config["features"]

            if feature != "location"

        ]

        input_col1, input_col2 = st.columns(
            2,
            gap="small"
        )


        # ----------------------------------------------------
        # CREATE INPUT FIELDS
        # ----------------------------------------------------

        for index, feature in enumerate(remaining_features):

            current_column = (
                input_col1 if index % 2 == 0
                else input_col2
            )

            with current_column:

                # NUMERICAL FEATURES.
                if feature in config["numeric_features"]:

                    details = config[
                        "numerical_defaults"
                    ][feature]

                    default = float(details["median"])

                    if feature == "BHK":

                        value = st.number_input(
                            "Number of BHK",
                            min_value=1.0,
                            max_value=20.0,
                            value=float(min(max(default, 1), 20)),
                            step=1.0
                        )

                    elif feature == "Area_sqft":

                        value = st.number_input(
                            "Property Area (Sq. Ft.)",
                            min_value=1.0,
                            max_value=100000.0,
                            value=float(min(max(default, 1), 100000)),
                            step=50.0
                        )

                    elif feature == "Bathroom":

                        value = st.number_input(
                            "Number of Bathrooms",
                            min_value=1.0,
                            max_value=20.0,
                            value=float(min(max(default, 1), 20)),
                            step=1.0
                        )

                    elif feature == "Balcony":

                        value = st.number_input(
                            "Number of Balconies",
                            min_value=0.0,
                            max_value=20.0,
                            value=float(min(max(default, 0), 20)),
                            step=1.0
                        )

                    else:

                        value = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default
                        )

                    property_data[feature] = value


                # CATEGORICAL FEATURES.
                else:

                    options = config[
                        "categorical_options"
                    ].get(
                        feature,
                        ["Unknown"]
                    )

                    options = options if options else ["Unknown"]

                    value = st.selectbox(
                        feature.replace("_", " ").title(),
                        options,
                        index=0,
                        key=f"property_{feature}",
                        format_func=lambda x: str(x)
                    )

                    property_data[feature] = value


        # PREDICTION BUTTON.
        predict_button = st.button(
            "Predict Property Price",
            use_container_width=True
        )


# ============================================================
# 9. GENERATE PROPERTY PRICE PREDICTION
# ============================================================

if "predicted_price" not in st.session_state:

    st.session_state.predicted_price = None

if "prediction_location" not in st.session_state:

    st.session_state.prediction_location = None


# Generate prediction when button is clicked.
if predict_button:

    try:

        input_data = pd.DataFrame(
            [
                {
                    feature: property_data[feature]
                    for feature in config["features"]
                }
            ]
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        prediction = max(0, prediction)

        st.session_state.predicted_price = prediction

        st.session_state.prediction_location = selected_location

        st.session_state.prediction_model = config.get(
            "model_name",
            "Machine Learning Model"
        )

    except Exception as error:

        st.session_state.predicted_price = None

        st.error(
            f"Prediction Error: {error}"
        )


# ============================================================
# 10. DISPLAY PREDICTION RESULT
# ============================================================

with right:

    if st.session_state.predicted_price is not None:

        result_price = format_price(
            st.session_state.predicted_price
        )

        result_location = st.session_state.prediction_location

        result_model = st.session_state.get(
            "prediction_model",
            "Machine Learning Model"
        )

        st.html(f"""
            <div class="result-card">

                <h3>
                    Estimated Property Value
                </h3>

                <div class="result-price">
                    {result_price}
                </div>

                <p class="result-note">
                    Your estimated property value
                    is generated using Machine Learning.
                </p>

                <hr style="border-color:#496078;">

                <p class="result-note">
                    <b>Selected Model:</b>
                    {result_model}
                </p>

                <p class="result-note">
                    <b>Location:</b>
                    {result_location}
                </p>

            </div>
        """)

    else:

        st.html("""
            <div class="result-card">

                <h3>
                    Your Prediction Will Appear Here
                </h3>

                <div class="result-price">
                    🏡
                </div>

                <p class="result-note">
                    Enter your property details and click
                    Predict Property Price to see your
                    estimated property value.
                </p>

            </div>
        """)


    # PROJECT INFORMATION CARD.
    st.html("""
        <div class="project-info">

            <h4>
                House Price Prediction using Machine Learning
            </h4>

            <p>
                Built with Python, Scikit-learn and Streamlit
            </p>

            <p>
                Created By Chaitanya Sandip Lakisare
            </p>

        </div>
    """)


