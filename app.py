
import streamlit as st
import pandas as pd

from models.classification_predictor import predict_asteroid_classification
from models.hybrid_predictor import predict_asteroid_diameter


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>
    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #D9534F;
        color: white;
        border: none;
        border-radius: 8px;
        width: 100%;
        height: 45px;
        font-size: 16px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #C64541;
        color: white;
        border: none;
    }

    .result-heading {
        font-size: 17px;
        font-weight: 600;
        color: #555555;
        margin-bottom: 8px;
    }

    .result-value {
        font-size: 30px;
        font-weight: 700;
        color: #D9534F;
    }

    .footer {
        text-align: center;
        color: #888888;
        font-size: 13px;
        padding: 25px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# DEFAULT INPUT VALUES
# ==================================================

PHA_DEFAULTS = {
    "pha_H": 20.0,
    "pha_e": 0.10,
    "pha_a": 1.50,
    "pha_i": 5.0,
    "pha_n": 0.50,
    "pha_om": 100.0,
    "pha_w": 150.0,
    "pha_ma": 50.0
}

DIAMETER_DEFAULTS = {
    "dia_H": 20.0,
    "dia_albedo": 0.15,
    "dia_e": 0.10,
    "dia_a": 1.50,
    "dia_i": 5.0,
    "dia_n": 0.50,
    "dia_om": 100.0,
    "dia_w": 150.0,
    "dia_ma": 50.0
}


# ==================================================
# RESET FUNCTIONS
# ==================================================

def reset_pha_inputs():

    for key, value in PHA_DEFAULTS.items():
        st.session_state[key] = value


def reset_diameter_inputs():

    for key, value in DIAMETER_DEFAULTS.items():
        st.session_state[key] = value


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🪐 Planetary Defense")
st.sidebar.caption("Asteroid Analysis System")

page = st.sidebar.radio(
    "Navigation",
    [
        "PHA Classification",
        "Diameter Prediction"
    ]
)


# ==================================================
# PAGE 1: PHA CLASSIFICATION
# ==================================================

if page == "PHA Classification":

    # Initialize PHA widget states
    for key, value in PHA_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.title("☄️ PHA Classification")

    st.write(
        "Enter the asteroid's orbital parameters to predict "
        "whether it is a Potentially Hazardous Asteroid."
    )

    st.divider()

    st.subheader("Asteroid Parameters")

    with st.form("pha_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            H = st.number_input(
                "Absolute Magnitude (H)",
                min_value=-5.0,
                max_value=40.0,
                step=0.1,
                key="pha_H",
                help="Measures an asteroid's intrinsic brightness. "
                     "Lower values generally indicate brighter objects."
            )

            e = st.number_input(
                "Eccentricity (e)",
                min_value=0.0,
                max_value=0.999,
                step=0.01,
                key="pha_e",
                help="Describes the shape of an asteroid's orbit. "
                     "Zero represents a circular orbit."
            )

            a = st.number_input(
                "Semi-major Axis (a) [AU]",
                min_value=0.001,
                step=0.01,
                key="pha_a",
                help="The average orbital distance from the Sun, "
                     "measured in Astronomical Units."
            )

        with col2:

            i = st.number_input(
                "Inclination (i) [Degrees]",
                min_value=0.0,
                max_value=180.0,
                step=0.1,
                key="pha_i",
                help="The tilt of the asteroid's orbital plane "
                     "relative to Earth's orbital plane."
            )

            n = st.number_input(
                "Mean Motion (n) [Degrees/day]",
                min_value=0.0,
                step=0.01,
                key="pha_n",
                help="The average angular speed of the asteroid "
                     "along its orbit."
            )

            om = st.number_input(
                "Longitude of Ascending Node (om)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="pha_om",
                help="Describes the orientation of the orbit "
                     "relative to a reference direction."
            )

        with col3:

            w = st.number_input(
                "Argument of Perihelion (w)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="pha_w",
                help="Specifies the orientation of the closest "
                     "point of the orbit to the Sun."
            )

            ma = st.number_input(
                "Mean Anomaly (ma)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="pha_ma",
                help="Represents the asteroid's orbital position "
                     "at a particular epoch."
            )

        st.write("")

        predict_pha = st.form_submit_button(
            "☄️ Predict PHA",
            use_container_width=True
        )

    reset_col, _ = st.columns([1, 2])

    with reset_col:

        st.button(
            "↺ Reset Inputs",
            on_click=reset_pha_inputs,
            use_container_width=True,
            key="reset_pha"
        )

    if predict_pha:

        asteroid_input = pd.DataFrame([{
            "H": H,
            "e": e,
            "a": a,
            "i": i,
            "n": n,
            "om": om,
            "w": w,
            "ma": ma
        }])

        try:

            result = predict_asteroid_classification(
                asteroid_input
            )

            probability = float(
                result["PHA_Probability"].iloc[0]
            )

            classification = result["Classification"].iloc[0]

            st.divider()
            st.subheader("Prediction Result")

            with st.container(border=True):

                if classification == "Potentially Hazardous":

                    st.error(
                        "☄️ Potentially Hazardous Asteroid"
                    )

                else:

                    st.success(
                        "🌍 Not Potentially Hazardous Asteroid"
                    )

                st.metric(
                    "PHA Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(
                    max(0.0, min(1.0, probability))
                )

                st.caption(
                    "Classification threshold: 27%"
                )

                st.caption(
                    "Probability estimated by the trained "
                    "Random Forest classification model."
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==================================================
# PAGE 2: DIAMETER PREDICTION
# ==================================================

elif page == "Diameter Prediction":

    # Initialize Diameter widget states
    for key, value in DIAMETER_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.title("📏 Asteroid Diameter Prediction")

    st.write(
        "Enter the asteroid's physical and orbital parameters "
        "to estimate its diameter."
    )

    st.divider()

    st.subheader("Asteroid Parameters")

    with st.form("diameter_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            H = st.number_input(
                "Absolute Magnitude (H)",
                min_value=-5.0,
                max_value=40.0,
                step=0.1,
                key="dia_H",
                help="Measures an asteroid's intrinsic brightness."
            )

            albedo = st.number_input(
                "Albedo",
                min_value=0.001,
                max_value=1.0,
                step=0.01,
                key="dia_albedo",
                help="The fraction of sunlight reflected by "
                     "the asteroid's surface."
            )

            e = st.number_input(
                "Eccentricity (e)",
                min_value=0.0,
                max_value=0.999,
                step=0.01,
                key="dia_e",
                help="Describes the shape of the asteroid's orbit."
            )

        with col2:

            a = st.number_input(
                "Semi-major Axis (a) [AU]",
                min_value=0.001,
                step=0.01,
                key="dia_a",
                help="Average orbital distance from the Sun."
            )

            i = st.number_input(
                "Inclination (i) [Degrees]",
                min_value=0.0,
                max_value=180.0,
                step=0.1,
                key="dia_i",
                help="Tilt of the asteroid's orbital plane."
            )

            n = st.number_input(
                "Mean Motion (n) [Degrees/day]",
                min_value=0.0,
                step=0.01,
                key="dia_n",
                help="Average angular speed of the asteroid."
            )

        with col3:

            om = st.number_input(
                "Longitude of Ascending Node (om)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="dia_om",
                help="Describes the orientation of the orbit."
            )

            w = st.number_input(
                "Argument of Perihelion (w)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="dia_w",
                help="Orientation of the closest orbital point."
            )

            ma = st.number_input(
                "Mean Anomaly (ma)",
                min_value=0.0,
                max_value=360.0,
                step=0.1,
                key="dia_ma",
                help="Represents the asteroid's orbital position."
            )

        st.write("")

        predict_diameter = st.form_submit_button(
            "📏 Predict Diameter",
            use_container_width=True
        )

    reset_col, _ = st.columns([1, 2])

    with reset_col:

        st.button(
            "↺ Reset Inputs",
            on_click=reset_diameter_inputs,
            use_container_width=True,
            key="reset_diameter"
        )

    if predict_diameter:

        asteroid_input = pd.DataFrame([{
            "H": H,
            "albedo": albedo,
            "e": e,
            "a": a,
            "i": i,
            "n": n,
            "om": om,
            "w": w,
            "ma": ma
        }])

        try:

            result = predict_asteroid_diameter(
                asteroid_input
            )

            predicted_diameter = float(
                result["Predicted_Diameter"].iloc[0]
            )

            physical_diameter = float(
                result["Physical_Diameter"].iloc[0]
            )

            predicted_residual = float(
                result["Predicted_Residual"].iloc[0]
            )

            st.divider()
            st.subheader("Prediction Result")

            with st.container(border=True):

                st.markdown(
                    '<div class="result-heading">'
                    'Estimated Asteroid Diameter'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-value">'
                    f'{predicted_diameter:.4f} km'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.divider()

                col1, col2 = st.columns(2)

                col1.metric(
                    "Physics-based Diameter",
                    f"{physical_diameter:.4f} km"
                )

                col2.metric(
                    "ML Residual Correction",
                    f"{predicted_residual:+.4f} km"
                )

                st.info(
                    "Final diameter = Physics-based estimate "
                    "+ Random Forest residual correction."
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    <strong>🪐 Planetary Defense Analytics</strong><br>
    Asteroid Classification & Diameter Prediction<br>
    NASA Small-Body Database | Machine Learning & Orbital Mechanics
</div>
""", unsafe_allow_html=True)
