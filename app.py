from flask import Flask, request, jsonify, Response
import json
import joblib
import numpy as np
from flasgger import Swagger
from collections import OrderedDict

# Initialize Flask app
app = Flask(__name__)
swagger = Swagger(app)

# Load the trained model
model = joblib.load('Credit_Card_Fraud_Detection_Model')
# Load the scaler that was fitted on the training data (saved from the notebook)
scaler = joblib.load('scaler')


@app.route('/')
def home():
    return " Credit Card Fraud Prediction API is running! Visit /apidocs for Swagger UI."


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict whether a Credit Card Transaction is Fraudulent or Not
    ---
    tags:
      - Credit Card Fraud Prediction
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - V1
            - V2
            - V3
            - V4
            - V5
            - V6
            - V7
            - V8
            - V9
            - V10
            - V11
            - V12
            - V13
            - V14
            - V15
            - V16
            - V17
            - V18
            - V19
            - V20
            - V21
            - V22
            - V23
            - V24
            - V25
            - V26
            - V27
            - V28
            - Amount
          properties:
            V1:
              type: number
              example: 1.19185711131486
            V2:
                type: number
                example: 0.26615071205963       
            V3:
              type: number
              example: 0.16648011335321
            V4:
              type: number
              example: 0.448154078460911
            V5:
              type: number
              example: 0.0600176492822243
            V6:
              type: number
              example: -0.0823608088155687
            V7:
              type: number
              example: -0.0788035716283323
            V8:
              type: number
              example: 0.0851016549148102
            V9:
              type: number
              example: -0.255425128109186
            V10:
              type: number
              example: -0.166974414004614
            V11:
              type: number
              example: 0.449779379453763
            V12:
              type: number
              example: -0.173173480254341
            V13:
              type: number
              example: 0.0627231690016476
            V14:
              type: number 
              example: 0.219599501987797
            V15:
              type: number
              example: 0.215153793735434
            V16:
              type: number
              example: -0.0574300762876625
            V17:
              type: number
              example: 0.266623037302087
            V18:
              type: number
              example: 0.166255906166883
            V19:
              type: number
              example: 0.448154078460911
            V20:
              type: number
              example: 0.0600176492822243
            V21:
              type: number
              example: -0.0823608088155687
            V22:
              type: number 
              example: -0.0788035716283323
            V23:
              type: number
              example: 0.0851016549148102
            V24:
              type: number
              example: -0.255425128109186
            V25:
              type: number
              example: -0.166974414004614
            V26:
              type: number
              example: 0.449779379453763
            V27:
              type: number
              example: -0.173173480254341
            V28:
                type: number
                example: 0.0627231690016476
            Amount:
                type: number
                description: Raw transaction amount (the API scales it internally)
                example: 149.62
    responses:
      200:
        description: Prediction result
        schema:
          type: object
          properties:
            Fraud:
              type: integer
              example: 0
    """

    data = request.get_json()

    # List of required fields
    required_fields = [
        'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
        'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19',
        'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
        'Amount'
    ]

    # Check for missing fields
    for field in required_fields:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

        # Check for empty or null values
        if data[field] is None or (isinstance(data[field], str) and not data[field].strip()):
            return jsonify({"error": f"Field '{field}' cannot be empty"}), 400

    # Type validation
    numeric_fields = [
        'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
        'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19',
        'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
        'Amount'
    ]

    for field in numeric_fields:
        if not isinstance(data[field], (int, float)):
            return jsonify({"error": f"Field '{field}' must be a number"}), 400


    # Logical range validation

    # Arrange features exactly as the model was trained
    features = np.array([[
        data['V1'], data['V2'], data['V3'], data['V4'], data['V5'],
        data['V6'], data['V7'], data['V8'], data['V9'], data['V10'],
        data['V11'], data['V12'], data['V13'], data['V14'], data['V15'],
        data['V16'], data['V17'], data['V18'], data['V19'], data['V20'],
        data['V21'], data['V22'], data['V23'], data['V24'], data['V25'],
        data['V26'], data['V27'], data['V28'], data['Amount']
    ]])

    # Amount was scaled with StandardScaler during training (the last feature),
    # so scale it the same way here before predicting
    features[:, -1] = scaler.transform(features[:, -1].reshape(-1, 1)).ravel()

    # Make prediction safely
    try:
        prediction = model.predict(features)
    except Exception as e:
        return jsonify({"error": f"Model prediction failed: {str(e)}"}), 500
    

    if int(prediction[0]) == 0:
        data = OrderedDict([
            ('predict', int(prediction[0])),
            ('Description', 'The transaction is Legitimate')
        ])
    else:
        data = OrderedDict([
            ('predict', int(prediction[0])),
            ('Description', 'The transaction is Fraudulent')
        ])

    return Response(json.dumps(data), mimetype='application/json')


if __name__ == "__main__":
    app.run(port=5000, debug=True)

