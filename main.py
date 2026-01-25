from src.components.data_ingestion import DataIngestion 
from src.exception.exception import CustomException
from src.entity.config_entity import DataIngestionConfig 
from src.entity.config_entity import TrainingPipelineConfig
from src.logging.logger import logging 
import sys 
import os 

if __name__ == '__main__':
    try:
        trainingpipelineconfig = TrainingPipelineConfig()
        dataingestionconfig = DataIngestionConfig(trainingpipelineconfig) 
        data_ingestion = DataIngestion(dataingestionconfig)
        logging.info("Initiate the data ingestion")
        dataingestionartifact = data_ingestion.initiate_data_ingestion()
        print(dataingestionartifact) 
    except Exception as e:
        raise CustomException(e, sys)
        