from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.utils.ml_utils.model.estimator import WineModel, CustomData

application = Flask(__name__)

app = application

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods = ['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        data = CustomData(
            fixed_acidity = request.form.get('fixed_acidity'),
            volatile_acidity = request.form.get('volatile_acidity'),
            citric_acid = request.form.get('citric_acid'),
            residual_sugar = request.form.get('residual_sugar'),
            chlorides = request.form.get('chlorides'),
            free_sulfur_dioxide = float(request.form.get('free_sulfur_dioxide')),
            total_sulfur_dioxide = float(request.form.get('total_sulfur_dioxide')),
            density = float(request.form.get('density')),
            pH = float(request.form.get('pH')),
            sulphates = float(request.form.get('sulphates')),
            alcohol = float(request.form.get('alcohol'))

        )


        pred_df = data.get_data_as_data_frame()
        print(pred_df)

        results = WineModel.predict(pred_df)
        return render_template('home.html', results = results[0])
    

if __name__ == "__main__":
    app.run(host = '0.0.0.0')