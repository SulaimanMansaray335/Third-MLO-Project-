import os
import sys
import json
import certifi
import pandas as pd 
import numpy as np
import pymongo
from src.exception.exception import CustomException
from src.logging.logger import logging
from dotenv import load_dotenv
load_dotenv()

MONGO_DB_URL = os.getenv('MONGO_DB_URL')
print(MONGO_DB_URL) 
ca = certifi.where()


class WineDataExtract():
    def __init__(self):
        try:
            pass
        except Exception as e:
            raise CustomException(e, sys)
        
    def csv_to_json_converter(self, file_path):
        try:
            data = pd.read_csv(file_path)
            data.reset_index(drop = True, inplace = True)
            records = list(json.loads(data.T.to_json()).values())
            return records
        except Exception as e:
            raise CustomException(e, sys)
        
    def insert_data_mongodb(self, records, database, collection):
        try:
            self.database = database
            self.collection = collection 
            self.records = records 
            self.mongo_client = pymongo.MongoClient(MONGO_DB_URL)
            self.database = self.mongo_client[self.database]
            self.collection = self.database[self.collection]
            self.collection.insert_many(self.records)
            return len(self.records)
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == '__main__':
    FILE_PATH =  'notebook\winedata.csv'
    DATABASE = 'tariqmansaray_db_user'
    Collection = 'WineData'
    wineobj = WineDataExtract()
    records = wineobj.csv_to_json_converter(file_path = FILE_PATH)
    print(records)
    no_of_records = wineobj.insert_data_mongodb(records, DATABASE, Collection)
    print(no_of_records)
