import os 
import sys
import pandas as pd
from src.exception.exception import CustomException
from src.logging.logger import logging
from src.constant.training_pipeline import SAVED_MODEL_DIR, MODEL_FILE_NAME 

class WineModel:
    def __init__(self, preprocessor, model):
        try:
            self.preprocessor = preprocessor
            self.model = model
        except Exception as e:
            raise CustomException(e, sys)
        
    def predict(self, x):
        try:
            x_transform = self.preprocessor.transform(x)
            y_hat = self.model.predict(x_transform)
            return y_hat
        except Exception as e:
            raise CustomException(e, sys)
        
class CustomData:
    def __init__( self,
        fixed_acidity: float,
        volatile_acidity: float,
        citric_acid: float,
        residual_sugar: float,
        chlorides: float,
        free_sulfur_dioxide: float,
        total_sulfur_dioxide: float,
        density: float, 
        pH: float,
        sulphates: float, 
        alcohol: float):

        self.fixed_acidity = fixed_acidity

        self.volatile_acidity = volatile_acidity

        self.citric_acid = citric_acid

        self.residual_sugar = residual_sugar

        self.chlorides = chlorides

        self.free_sulfur_dioxide = free_sulfur_dioxide

        self.total_sulfur_dioxide = total_sulfur_dioxide

        self.density = density 

        self.pH = pH 

        self.sulphates = sulphates 

        self.alcohol = alcohol 


    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "fixed_acidity": [self.fixed_acidity],
                "volatile_acidity": [self.volatile_acidity],
                "citric_acid": [self.citric_acid],
                "residual_sugar": [self.residual_sugar],
                "chlorides": [self.chlorides],
                "free_sulfur_dioxide": [self.free_sulfur_dioxide],
                "total_sulfur_dioxide": [self.total_sulfur_dioxide],
                "density": [self.density],
                "pH": [self.pH],
                "sulphates": [self.sulphates],
                "alcohol": [self.alcohol]
            }

            return pd.DataFrame(custom_data_input_dict)
        
        except Exception as e:
            raise CustomException(e, sys)