import pandas as pd
import numpy as np
from flask import Flask, request, render_template, jsonify
import pickle

app = Flask(__name__)

model    = pickle.load(open("ev_model.pkl", "rb"))
le_brand = pickle.load(open("le_brand.pkl", "rb"))
le_model = pickle.load(open("le_model.pkl", "rb"))

BRANDS = sorted(le_brand.classes_.tolist())
MODELS = sorted(le_model.classes_.tolist())


df_for_map = pd.read_csv('ev_features.csv')


BRAND_MODEL_YEAR_MAP = {}
for brand in BRANDS:
    BRAND_MODEL_YEAR_MAP[brand] = {}
    brand_df = df_for_map[df_for_map['Brand'] == brand]
    models = brand_df['Model'].unique()
    
    for evmodel in models:
        years = sorted(brand_df[brand_df['Model'] == evmodel]['Year'].unique().tolist())
        BRAND_MODEL_YEAR_MAP[brand][evmodel] = years


@app.route("/")
def home():
    return render_template("index.html", brands=BRANDS, full_map=BRAND_MODEL_YEAR_MAP)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form

        brand      = data["brand"]
        ev_model   = data["model"]
        year       = int(data["year"])
        mileage    = int(data["mileage"])
        from_dealer = int(data["from_dealer"])   # 1 or 0
        chargers   = int(data["chargers"])

        ev_age         = 2026 - year
        age_vs_mileage  = ev_age * mileage
        brand_encoded  = le_brand.transform([brand])[0]
        model_encoded  = le_model.transform([ev_model])[0]

        features = np.array([[
            ev_age,
            mileage,
            age_vs_mileage,
            from_dealer,
            brand_encoded,
            model_encoded,
            chargers
        ]])

        prediction = model.predict(features)
        output = round(float(prediction[0]), 0)

        output_formatted = f"€{output:,.0f}"

        return render_template(
            "index.html",
            brands=BRANDS,
            full_map=BRAND_MODEL_YEAR_MAP,
            prediction_text=f"{output:,.0f}".replace(",", ".") + " €",
            selected_brand=brand,
            selected_model=ev_model,
            selected_year=year,
            selected_mileage=mileage,
            selected_dealer=from_dealer,
            selected_chargers=chargers,
        )

    except Exception as e:
        return render_template(
            "index.html",
            brands=BRANDS,
            full_map=BRAND_MODEL_YEAR_MAP,
            prediction_text=f"Something went wrong: {str(e)}. Please check your inputs."
        )


@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        data = request.json

        brand      = data["brand"]
        ev_model   = data["model"]
        year       = int(data["year"])
        mileage    = int(data["mileage"])
        from_dealer = int(data["from_dealer"])
        chargers   = int(data["chargers"])

        ev_age        = 2026 - year
        age_vs_mileage = ev_age * mileage
        brand_encoded = le_brand.transform([brand])[0]
        model_encoded = le_model.transform([ev_model])[0]

        features = np.array([[
            ev_age,
            mileage,
            age_vs_mileage,
            from_dealer,
            brand_encoded,
            model_encoded,
            chargers
        ]])

        prediction = model.predict(features)
        output = round(float(prediction[0]), 0)

        return jsonify({
            "estimated_price_eur": output,
            "inputs": {
                "brand": brand,
                "model": ev_model,
                "year": year,
                "mileage_km": mileage,
                "from_dealer": from_dealer,
                "chargers_10km": chargers
            }
        })

    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}. Required: brand, model, year, mileage, from_dealer, chargers"}), 400

    except ValueError as e:
        return jsonify({"error": f"Invalid value: {e}"}), 400

    except Exception as e:
        return jsonify({"error": f"Something went wrong: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True)