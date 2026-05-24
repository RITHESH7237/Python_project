import pandas as pd
import re
class DataCleaning:
    def __init__(self, file_path):
        self.file_path = file_path

    def clean_data(self):
        v = pd.read_csv(self.file_path)
        print(v)
        print(v.columns)
        print(v.info())
m= DataCleaning('day.csv')
m.v['dteday'] = pd.to_datetime(m.v['dteday'])
m.v['year'] = m.v['dteday'].dt.year 