from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
# defer heavy model import until needed to avoid native runtime crashes at startup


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
        try:
            from src.utils.ml_utils.model.estimator import WineModel, CustomData
        except Exception as e:
            return render_template('home.html', results=f"Model import error: {e}")

        def to_float(field_name, default=0.0):
            val = request.form.get(field_name)
            try:
                return float(val)
            except Exception:
                return default

        data = CustomData(
            fixed_acidity = to_float('fixed_acidity'),
            volatile_acidity = to_float('volatile_acidity'),
            citric_acid = to_float('citric_acid'),
            residual_sugar = to_float('residual_sugar'),
            chlorides = to_float('chlorides'),
            free_sulfur_dioxide = to_float('free_sulfur_dioxide'),
            total_sulfur_dioxide = to_float('total_sulfur_dioxide'),
            density = to_float('density'),
            pH = to_float('pH'),
            sulphates = to_float('sulphates'),
            alcohol = to_float('alcohol')
        )

        pred_df = data.get_data_as_data_frame()
        # ensure numeric dtypes for all columns
        try:
            pred_df = pred_df.apply(pd.to_numeric, errors='raise')
        except Exception:
            pred_df = pred_df.apply(pd.to_numeric, errors='coerce')
        # load saved model or preprocessor+model and call predict on an instance
        try:
            import os
            from src.utils.main_utils.utils import load_obj
            from src.constant.training_pipeline import SAVED_MODEL_DIR, MODEL_FILE_NAME

            model_obj = None
            candidate_paths = [os.path.join(SAVED_MODEL_DIR, MODEL_FILE_NAME), "final_model/model.pk1"]
            for p in candidate_paths:
                if os.path.exists(p):
                    model_obj = load_obj(p)
                    break

            if model_obj is None:
                return render_template('home.html', results="Model file not found. Train the model and ensure the saved model exists at saved_models/model.pk1 or final_model/model.pk1")

            # If saved object is an instance of WineModel, call its predict
            if isinstance(model_obj, WineModel):
                results = model_obj.predict(pred_df)
            else:
                # model_obj may be a raw sklearn model or a preprocessor. Try to handle both cases.
                # If model_obj has a callable predict that accepts transformed data, try to find a preprocessor.
                if hasattr(model_obj, 'predict') and callable(model_obj.predict):
                    # try loading a preprocessor from common locations
                    preprocessor = None
                    preproc_candidates = [os.path.join(SAVED_MODEL_DIR, 'preprocessing.pk1'), 'final_model/preprocessor.pk1', 'final_model/model.pk1']
                    for pp in preproc_candidates:
                        if os.path.exists(pp):
                            try:
                                preprocessor = load_obj(pp)
                                break
                            except Exception:
                                preprocessor = None

                    if preprocessor is not None and hasattr(preprocessor, 'transform'):
                        x_input = preprocessor.transform(pred_df)
                    else:
                        x_input = pred_df

                    results = model_obj.predict(x_input)
                else:
                    return render_template('home.html', results='Loaded object is not a model and cannot predict')

        except Exception as e:
            return render_template('home.html', results=f"Prediction error: {e}")

        # results may be array-like
        try:
            display = results[0]
        except Exception:
            display = results

        return render_template('home.html', results=display)
    

if __name__ == "__main__":
    app.run(host = '0.0.0.0')