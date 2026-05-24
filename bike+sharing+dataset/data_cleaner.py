import pandas as pd
import re

class BikeRentalCleaner:
    """
    A simple, human-written class to clean and prepare raw bike data.
    """
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None

    def load_data(self):
        try:
            self.df = pd.read_csv(self.file_path)
            print(f"📊 Loaded: {self.file_path}")
        except FileNotFoundError:
            print(f"❌ Error: Could not find '{self.file_path}'")

    def clean_column_names(self):
        """Simplifies column headers using lowercase and basic regex."""
        if self.df is not None:
            # Strip outer spaces and force lowercase
            self.df.columns = self.df.columns.str.strip().str.lower()
            # Regex: Remove any weird special characters or punctuation symbols
            self.df.columns = self.df.columns.str.replace(r'[^a-zA-Z0-9_]', '', regex=True)

    def handle_missing_values(self):
        """Removes rows with missing cells in key columns."""
        if self.df is not None:
            critical_cols = ['cnt', 'temp', 'hum', 'windspeed']
            # Find matching columns present in the file and drop rows with empty cells
            existing_cols = [col for col in critical_cols if col in self.df.columns]
            self.df.dropna(subset=existing_cols, inplace=True)

    def verify_math_totals(self):
        """Fixes any system recording errors where casual + registered != cnt."""
        if self.df is not None and {'casual', 'registered', 'cnt'}.issubset(self.df.columns):
            # Recalculate cnt automatically to ensure perfect data integrity
            self.df['cnt'] = self.df['casual'] + self.df['registered']

    def fix_date_format(self):
        """Changes text dates into actual chronological datetimes."""
        if self.df is not None and 'dteday' in self.df.columns:
            self.df['dteday'] = pd.to_datetime(self.df['dteday'])

    def run_cleaner(self, save_name: str):
        """Executes all cleaning steps sequentially."""
        self.load_data()
        self.clean_column_names()
        self.handle_missing_values()
        self.verify_math_totals()
        self.fix_date_format()
        if self.df is not None:
            self.df.to_csv(save_name, index=False)
            print(f"💾 Clean file saved as: {save_name}")
        return self.df