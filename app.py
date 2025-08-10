import streamlit as st
import pickle
import numpy as np

# --------------------
# Load the trained model
# --------------------
model = pickle.load(open("car_price_model.pkl", "rb"))

# --------------------
# Mapping dictionaries (same as training with map())
# --------------------
fuel_map = {'Diesel': 0, 'Petrol': 1, 'CNG': 2}
seller_map = {'Dealer': 1, 'Individual': 0}
trans_map = {'Manual': 0, 'Automatic': 1}
owner_map = {
    'First Owner': 0,
    'Second Owner': 1,
}
mileage_unit_map = {'kmpl': 0, 'km/kg': 1}

# --------------------
# Streamlit UI
# --------------------
st.title("🚗 Car Price Prediction App")
st.write("Fill in the car details to get an estimated selling price.")

# Input fields
year = st.number_input("Year of Manufacture", min_value=1990, max_value=2025, value=2015)
km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=1000000, value=50000)
fuel = st.selectbox("Fuel Type", list(fuel_map.keys()))
seller_type = st.selectbox("Seller Type", list(seller_map.keys()))
transmission = st.selectbox("Transmission", list(trans_map.keys()))
owner = st.selectbox("Owner Type", list(owner_map.keys()))
seats = st.number_input("Number of Seats", min_value=2, max_value=10, value=5)
max_power = st.number_input("Max Power (in bhp)", min_value=0.0, max_value=500.0, value=80.0)
mileage_unit = st.selectbox("Mileage Unit", list(mileage_unit_map.keys()))
mileage = st.number_input("Mileage", min_value=0.0, max_value=50.0, value=20.0)
engine = st.number_input("Engine Capacity (CC)", min_value=500, max_value=5000, value=1200)

# Prediction
if st.button("Predict Price"):
    try:
        # Apply same mappings used in training
        fuel_encoded = fuel_map[fuel]
        seller_encoded = seller_map[seller_type]
        trans_encoded = trans_map[transmission]
        owner_encoded = owner_map[owner]
        mileage_unit_encoded = mileage_unit_map[mileage_unit]

        # Arrange features in SAME ORDER as training
        input_data = np.array([[year, km_driven, fuel_encoded, seller_encoded,
                                trans_encoded, owner_encoded, seats, max_power,
                                mileage_unit_encoded, mileage, engine]])
        
        prediction = model.predict(input_data)[0]

        st.success(f"💰 Estimated Selling Price: ₹ {prediction:,.2f}")
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")

st.caption("Model trained using RandomForestRegressor with mapped categorical values.")
