from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return "Urimai AI Backend Running 🚀"

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
except FileNotFoundError:
    print("Warning: Model files not found. Ensure train.py is run before deployment.")
    model = None
    vectorizer = None

candidates = pd.read_csv("candidates.csv")

def get_response(intent, state="Tamil Nadu", city="Chennai"):
    # Mapping common state names to match CSV data short-codes
    state_map = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP"}
    csv_state = state_map.get(state, state)

    if intent == "name_missing":
        return [
            "Check your name on NVSP portal",
            "Apply using Form 6",
            "Upload documents",
            "Track status"
        ]

    elif intent == "vote_issue":
        return [
            "Inform polling officer immediately",
            "Request tendered vote",
            "File complaint"
        ]

    elif intent == "apply_voter":
        return [
            "Go to https://nvsp.in",
            "Fill Form 6",
            "Upload documents",
            "Submit and track"
        ]

    elif intent == "checklist":
        return [
            "Carry ID proof",
            "Check polling booth",
            "No mobile allowed inside"
        ]

    elif intent == "candidates":
        data = candidates[
            (candidates["state"].str.contains(csv_state, case=False, na=False))
        ]
        
        if len(data) == 0:
            return [f"No candidates found for {state}"]

        return [
            f"🇮🇳 {row['name']} ({row['party']}) - Age: {row['age']}, Criminal Cases: {row['criminal_cases']}"
            for _, row in data.iterrows()
        ]

    return ["Try asking about voter ID, candidates, or voting issues"]

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    message = data.get("message", "")
    state = data.get("state", "Tamil Nadu")
    city = data.get("city", "Chennai")

    if model is None or vectorizer is None:
        return jsonify({"response": ["AI model is currently initializing. Please try again later."]}), 503

    # Classify intent using ML model
    X = vectorizer.transform([message])
    intent = model.predict(X)[0]

    # Get response based on intent
    response = get_response(intent, state, city)

    return jsonify({"intent": intent, "response": response, "state": state, "city": city})

@app.route("/candidates", methods=["POST"])
def get_candidates():
    data = request.json
    state = data.get("state", "Tamil Nadu")
    city = data.get("city", "Chennai")

    # Filter candidates by state and city
    filtered = candidates[
        (candidates["state"].str.contains(state, case=False, na=False)) &
        (candidates["city"].str.contains(city, case=False, na=False))
    ]
    
    if len(filtered) == 0:
        return jsonify({
            "candidates": [],
            "message": f"No candidates found for {city}, {state}"
        })

    candidate_list = [
        {
            "name": row['name'],
            "party": row['party'],
            "age": row.get('age', 'N/A'),
            "education": row.get('education', 'N/A'),
            "criminal_cases": row.get('criminal_cases', 0)
        }
        for _, row in filtered.iterrows()
    ]

    return jsonify({"candidates": candidate_list, "message": f"Found {len(candidate_list)} candidates"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))