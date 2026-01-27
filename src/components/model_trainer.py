import os 
import sys 
import numpy as np
from src.exception.exception import CustomException
from src.logging.logger import logging
from src.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from src.entity.config_entity import ModelTrainerConfig 
from src.utils.main_utils.utils import save_obj, load_obj
from src.utils.main_utils.utils import load_numpy_array_data, evaluate_models
from src.utils.ml_utils.model.estimator import WineModel
from src.utils.ml_utils.metric.regression_metric import get_regression_score 
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error 
from sklearn.linear_model import ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from xgboost.sklearn import XGBRegressor
import mlflow

class ModelTrainer:
    def __init__(self, model_trainer_config:ModelTrainerConfig, data_transformation_artifact:DataTransformationArtifact):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise CustomException(e, sys)
        
    def track_mlflow(self, best_model, regressionmetric):
        with mlflow.start_run():
            r2_score = regressionmetric.r2_score
            mae_score = regressionmetric.mean_absolute_error
            mse_score = regressionmetric.mean_squared_error

            mlflow.log_metric("r2_score", r2_score)
            mlflow.log_metric("mae_score", mae_score)
            mlflow.log_metric("mse_score", mse_score)
            mlflow.sklearn.log_model(best_model, "model")
        
    def train_model(self, x_train, y_train, x_test, y_test):
        models = {
                "Elastic Net": ElasticNet(max_iter = 100000),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(verbose = 1),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "Adaboost Regressor": AdaBoostRegressor(),
                "XGBoost Regressor": XGBRegressor(random_state = 0, objective = "reg:squarederror", tree_method = "hist", n_jobs = -1)
            }
        params = {
                "Elastic Net":{
                "alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100], 
                "l1_ratio": np.arange(0.05, 1.05, 0.05)},
                
                "Decision Tree":{
                "criterion": ["squared_error", "absolute_error", "friedman_mse"],
                "splitter": ["best", "random"],
                "max_features": ["sqrt", "log2"]
                },

                "Random Forest":{
                "n_estimators": [200, 500],
                "criterion": ["squared_error", "absolute_error", "friedman_mse"], 
                "max_depth": [None, 5, 10], 
                "min_samples_split": [2, 5]},
                
                "K-Neighbors Regressor":{
                "n_neighbors": [3, 5, 7, 11], 
                "weights": ["uniform", "distance"]},
                
                "Adaboost Regressor":{
                "n_estimators": [100, 300, 600], 
                "learning_rate": [0.01, 0.05, 0.1, 0.2], 
                "loss": ["linear", "square", "exponential"]},

                "XGBoost Regressor":{
                "n_estimators": [100, 300, 600],
                "max_depth": [3, 5, 8],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "min_child_weight": [1, 5],
                "reg_alpha": [0.0, 0.1, 1.0],
                "reg_lambda": [1.0, 5.0, 10.0]
            }

        }
        model_report:dict = evaluate_models(x_train = x_train, y_train = y_train, x_test = x_test, 
                                            y_test = y_test, models = models, param = params)
        
        best_model_score = max(sorted(model_report.values()))

        best_model_name = list(model_report.keys())[
            list(model_report.values()).index(best_model_score)
        ]
        best_model = models[best_model_name]
        y_train_pred = best_model.predict(x_train)

        regression_train_metric = get_regression_score(y_true = y_train, y_pred = y_train_pred)

        self.track_mlflow(best_model, regression_train_metric)

        y_test_pred = best_model.predict(x_test)

        regression_test_metric = get_regression_score(y_true = y_test, y_pred = y_test_pred)

        self.track_mlflow(best_model, regression_test_metric)

        preprocessor = load_obj(file_path = self.data_transformation_artifact.transformed_object_file_path)

        model_dir_path = os.path.dirname(self.model_trainer_config.trained_model_file_path)
        os.makedirs(model_dir_path, exist_ok = True)

        Wine_Model = WineModel(preprocessor = preprocessor, model = best_model)
        save_obj(self.model_trainer_config.trained_model_file_path, obj = Wine_Model)

        save_obj("final_model/model.pk1", best_model)

        model_trainer_artifact = ModelTrainerArtifact(trained_model_file_path = self.model_trainer_config.trained_model_file_path,
                             train_metric_artifact = regression_train_metric,
                             test_metric_artifact = regression_test_metric
                            ) 
        logging.info(f"Model trainer artifact: {model_trainer_artifact}")
        return model_trainer_artifact


        
    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_file_path = self.data_transformation_artifact.transformed_train_file_path
            test_file_path = self.data_transformation_artifact.transformed_test_file_path

            train_arr = load_numpy_array_data(train_file_path)
            test_arr = load_numpy_array_data(test_file_path)

            x_train, y_train, x_test, y_test = (
                train_arr[:, :-1],
                train_arr[:, -1],
                test_arr[:, :-1],
                test_arr[:, -1]
            )

            model = self.train_model(x_train, y_train, x_test, y_test)
        except Exception as e:
            raise CustomException(e, sys)