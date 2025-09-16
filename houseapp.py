import streamlit as st
import pickle
import pandas as pd

# Load saved model 
model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Set page config
st.set_page_config(page_title="Chandigarh House Price Predictor", layout="centered")

# Apply Dark Mode Styling
st.markdown("""
    <style>
    .stApp {
        background-color: #121212;
        color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
    }
    h1, h2, h4 {
        color: #90ee90;
        font-weight: bold;
        text-align: center;
    }
    label, .css-1cpxqw2 {
        color: #e0e0e0 !important;
        font-weight: 600 !important;
    }
    .stButton>button {
        background-color: #4caf50;
        color: white;
        font-weight: bold;
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>🏡 Chandigarh House Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<h4>Enter the house details to get an estimated price</h4>", unsafe_allow_html=True)

# Session state for storing predictions
if "history" not in st.session_state:
    st.session_state.history = []

# Input Form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("📐 Area (in sqft)", value=1200, min_value=100, max_value=20000, step=50)
        location = st.selectbox("📍 Location", ['Dhakoli', 'New chandigarh mohali', 'Sunny Enclave'])
        facing = st.selectbox("🧭 Facing Direction", ['east', 'north', 'northeast', 'south', 'west'])
        furnished = st.radio("🛋️ Furnished", ['Yes', 'No'], horizontal=True)
        lift = st.radio("🛗 Lift(s)", ['Yes', 'No'], horizontal=True)
        power_backup = st.radio("🔌 Full Power Backup", ['Yes', 'No'], horizontal=True)
        security = st.radio("🚨 24 X 7 Security", ['Yes', 'No'], horizontal=True)
        play_area = st.radio("🧒 Children's play area", ['Yes', 'No'], horizontal=True)
        club_house = st.radio("🏘️ Club House", ['Yes', 'No'], horizontal=True)
        gym = st.radio("🏋️ Gymnasium", ['Yes', 'No'], horizontal=True)

    with col2:
        pool = st.radio("🏊 Swimming Pool", ['Yes', 'No'], horizontal=True)
        sports = st.radio("⚽ Sports Facility", ['Yes', 'No'], horizontal=True)
        jogging = st.radio("🏃 Jogging Track", ['Yes', 'No'], horizontal=True)
        gardens = st.radio("🌳 Landscaped Gardens", ['Yes', 'No'], horizontal=True)
        car_parking = st.radio("🚘 Car Parking", ['Yes', 'No'], horizontal=True)
        hospital = st.radio("🏥 Nearby Hospital", ['Yes', 'No'], horizontal=True)
        school = st.radio("🏫 Nearby School", ['Yes', 'No'], horizontal=True)
        mall = st.radio("🛍️ Nearby Shopping Mall", ['Yes', 'No'], horizontal=True)

    submitted = st.form_submit_button("🔍 Predict Price")

if submitted:
    try:
        def yn_to_bin(value): return 1 if value == 'Yes' else 0

        input_data = {
            'Area': [area],
            'location': [location],
            'facing': [facing],
            'furnished': [yn_to_bin(furnished)],
            'Lift(s)': [yn_to_bin(lift)],
            'Full Power Backup': [yn_to_bin(power_backup)],
            '24 X 7 Security': [yn_to_bin(security)],
            "Children's play area": [yn_to_bin(play_area)],
            'Club House': [yn_to_bin(club_house)],
            'Gymnasium': [yn_to_bin(gym)],
            'Swimming Pool': [yn_to_bin(pool)],
            'Sports Facility': [yn_to_bin(sports)],
            'Jogging Track': [yn_to_bin(jogging)],
            'Landscaped Gardens': [yn_to_bin(gardens)],
            'Car Parking': [yn_to_bin(car_parking)],
            'Hospital': [yn_to_bin(hospital)],
            'School': [yn_to_bin(school)],
            'Shopping Mall': [yn_to_bin(mall)]
        }

        df_input = pd.DataFrame(input_data)

        cat_cols = ['location', 'facing', 'furnished', 'Lift(s)', 'Full Power Backup',
                    '24 X 7 Security', "Children's play area", 'Club House', 'Gymnasium',
                    'Swimming Pool', 'Sports Facility', 'Jogging Track', 'Landscaped Gardens',
                    'Car Parking', 'Hospital', 'School', 'Shopping Mall']

        df_cat_encoded = pd.DataFrame(encoder.transform(df_input[cat_cols]), columns=encoder.get_feature_names_out(cat_cols))
        df_num_scaled = pd.DataFrame(scaler.transform(df_input[['Area']]), columns=['Area'])
        final_input = pd.concat([df_num_scaled, df_cat_encoded], axis=1).reindex(columns=columns, fill_value=0)

        prediction = model.predict(final_input)[0]
        formatted_price = f"₹ {int(prediction):,}"

        st.session_state.history.append({"Area": area, "Location": location, "Prediction": formatted_price})

        st.markdown(f"<h2 style='text-align:center; color:#90ee90;'>💰 Estimated Price: {formatted_price}</h2>", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# Show prediction history
if st.session_state.history:
    st.markdown("---")
    st.markdown("<h4 style='text-align:center;'>📜 Prediction History</h4>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.history))
