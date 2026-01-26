import sys 
from src.entity.artifact_entity import RegressionMetricArtifact 
from src.exception.exception import CustomException 
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def get_regression_score(y_true, y_pred) -> RegressionMetricArtifact:
    try:
        model_r2_score = r2_score(y_true, y_pred)
        model_mae_score = mean_absolute_error(y_true, y_pred)
        model_mse_score = np.sqrt(mean_squared_error(y_true, y_pred))

        regression_metric = RegressionMetricArtifact(
            r2_score = model_r2_score,
            mean_absolute_error = model_mae_score,
            mean_Squared_error = model_mse_score
        )
        return regression_metric
    except Exception as e:
        raise CustomException(e, sys)