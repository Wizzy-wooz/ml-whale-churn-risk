import pandas as pd
from typing import Dict, Any, List

class FeatureEngineeringPipeline:
    """
    A pipeline for creating and engineering features from preprocessed data.

    This class handles feature engineering steps including:
    - Creating lag features for time series data

    Args:
        config (Dict[str, Any]): Configuration dictionary containing feature engineering parameters
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config['feature_engineering']
        self.groupby_columns = self.config.get('groupby_columns', [])
        self.time_column = self.config.get('time_column', 'datetime')

    @staticmethod
    def add_lag_feats(
        df: pd.DataFrame,
        params: Dict[str, List[int]],
        groupby_columns: List[str],
        time_column: str
    ) -> pd.DataFrame:
        """
        Add lag features to the DataFrame based on specified parameters.

        Args:
            df (pd.DataFrame): Input DataFrame
            params (Dict[str, List[int]]): Dictionary containing feature names and their corresponding lag periods.
                Example: {
                    'col1': [1, 2, 3],
                    'col2': [1, 5, 10],
                    ...
                }

        Returns:
            pd.DataFrame: DataFrame with added lag features
        """
        available_group_cols = [col for col in groupby_columns if col in df.columns]
        if time_column in df.columns:
            sort_cols = available_group_cols + [time_column] if available_group_cols else [time_column]
            df = df.sort_values(sort_cols).reset_index(drop=True)

        for feat, lags in params.items():
            for lag in lags:
                lag_col = f'{feat}_lag_{lag}'
                if available_group_cols:
                    df[lag_col] = df.groupby(available_group_cols)[feat].shift(lag)
                    df[lag_col] = df.groupby(available_group_cols)[lag_col].bfill()
                else:
                    df[lag_col] = df[feat].shift(lag).bfill()
        return df 

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute the complete feature engineering pipeline on the input DataFrame.

        Args:
            df (pd.DataFrame): Input DataFrame to be processed

        Returns:
            pd.DataFrame: DataFrame with engineered features including lag features
        """
        df = self.add_lag_feats(
            df=df,
            params=self.config['lag_params'],
            groupby_columns=self.groupby_columns,
            time_column=self.time_column
        )
        return df 
