import os
from pathlib import Path

import pandas as pd
from typing import Dict, Any, Iterable, List



class DataManager:
    """
    A utility class responsible for handling all data-related I/O operations
    and transformations used across the ML pipeline.

    Responsibilities:
    - Initializing production database
    - Loading and saving parquet files
    - Appending new data to existing datasets
    - Slicing or filtering data by timestamp
    - Saving predictions incrementally
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the DataManager with a configuration dictionary.

        Args:
            config (Dict[str, Any]): Configuration parameters for paths and filenames.
        """
        self.config = config

    @staticmethod
    def _read_data(path: str) -> pd.DataFrame:
        suffix = Path(path).suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        return pd.read_parquet(path)

    @staticmethod
    def _write_data(df: pd.DataFrame, path: str) -> None:
        suffix = Path(path).suffix.lower()
        if suffix == ".csv":
            df.to_csv(path, index=False)
            return
        df.to_parquet(path, index=False)

    @staticmethod
    def _read_data_with_fallback(paths: Iterable[str]) -> pd.DataFrame:
        """
        Try reading a dataset file from multiple paths.
        Useful in Docker when bind mounts are present but unreadable.
        """
        errors = []
        for path in paths:
            try:
                return DataManager._read_data(path)
            except (FileNotFoundError, PermissionError, OSError) as exc:
                errors.append(f"{path}: {exc}")

        joined = " | ".join(errors)
        raise FileNotFoundError(f"Unable to read dataset from any candidate path. {joined}")

    @staticmethod
    def _candidate_read_paths(path: str) -> List[str]:
        """
        Build candidate read paths for local and container execution.
        """
        candidates: List[str] = []
        seen = set()

        def _add(candidate: Path) -> None:
            candidate_str = str(candidate)
            if candidate_str not in seen:
                seen.add(candidate_str)
                candidates.append(candidate_str)

        p = Path(path)
        _add(p)

        if p.is_absolute():
            # Runtime writes often target /data; image-seeded source files live in /app/data.
            path_str = str(p)
            if path_str.startswith("/data/"):
                _add(Path("/app/data") / path_str.removeprefix("/data/"))
        else:
            normalized = str(p).lstrip("./")
            _add(Path("/app") / normalized)

        return candidates

    def initialize_prod_database(self) -> None:
        """
        Initialize the production database by copying the raw database
        into the production folder.

        Returns:
            None
        """
        raw_data_name = self.config['data_manager']['raw_database_name']
        configured_raw_path = os.path.join(
            self.config['data_manager']['raw_data_folder'],
            raw_data_name
        )
        bundled_raw_path = str(Path("/app/data/raw_data") / raw_data_name)
        # Prefer image-seeded data to ensure deterministic startup across runs.
        raw_data_candidates = [bundled_raw_path, configured_raw_path]

        prod_data_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            self.config['data_manager']['prod_database_name']
        )
        os.makedirs(os.path.dirname(prod_data_path), exist_ok=True)

        df = self._read_data_with_fallback(raw_data_candidates)
        # Save the data to the prod folder to initialize production "database"
        self._write_data(df, prod_data_path)

        # If the prediction file exist from the previous runs, we delete it
        prediction_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            self.config['data_manager']['real_time_prediction_data_name']
        )
        if os.path.exists(prediction_path):
            os.remove(prediction_path)

        # Ensure real-time inference source data exists in runtime data folder.
        real_time_name = self.config['data_manager']['real_time_data_prod_name']
        real_time_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            real_time_name
        )
        bundled_real_time_path = str(Path("/app/data/prod_data") / real_time_name)
        real_time_candidates = [bundled_real_time_path, real_time_path]
        df_real_time = self._read_data_with_fallback(real_time_candidates)
        self._write_data(df_real_time, real_time_path)

    @staticmethod
    def append_data(current_data: pd.DataFrame, new_data: pd.DataFrame) -> pd.DataFrame:
        """
        Append new data to an existing DataFrame and reset the index.

        Args:
            current_data (pd.DataFrame): The existing base data.
            new_data (pd.DataFrame): The new data to append.

        Returns:
            pd.DataFrame: Combined DataFrame with continuous index.
        """
        df = pd.concat([current_data, new_data], axis=0)
        df.reset_index(inplace=True, drop=True)
        return df

    @staticmethod
    def get_n_last_points(data: pd.DataFrame, n: int) -> pd.DataFrame:
        """
        Retrieve the last `n` rows from a DataFrame.

        Args:
            data (pd.DataFrame): Source DataFrame.
            n (int): Number of rows to retrieve from the end.

        Returns:
            pd.DataFrame: The last `n` rows.
        """
        return data.iloc[-n:].copy()

    @staticmethod
    def get_timestamp_data(data: pd.DataFrame, timestamp: str) -> pd.DataFrame:
        """
        Filter the DataFrame to get all rows with a matching datetime.

        Args:
            data (pd.DataFrame): DataFrame containing a 'datetime' column.
            timestamp (str): Timestamp string to match.

        Returns:
            pd.DataFrame: Filtered rows where 'datetime' matches the input timestamp.
        """
        return data.loc[pd.to_datetime(data['datetime']) == pd.to_datetime(timestamp)].copy()

    @staticmethod
    def load_data(path: str) -> pd.DataFrame:
        """
        Load a DataFrame from a parquet file.

        Args:
            path (str): Path to the parquet file.

        Returns:
            pd.DataFrame: Loaded data.
        """
        candidate_paths = DataManager._candidate_read_paths(path)
        return DataManager._read_data_with_fallback(candidate_paths)

    @staticmethod
    def save_data(data: pd.DataFrame, path: str) -> None:
        """
        Save a DataFrame to a CSV file.

        Args:
            data (pd.DataFrame): Data to be saved.
            path (str): Output file path.

        Returns:
            None
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        DataManager._write_data(data, path)

    def save_predictions(self, df_pred: pd.DataFrame, current_timestamp: pd.Timestamp) -> None:
        """
        Save predictions to the production CSV file.
        Appends to the existing file unless it's the first timestamp, in which case it overwrites.

        Args:
            df_pred (pd.DataFrame): Prediction rows for the current scoring timestamp.
            current_timestamp (pd.Timestamp): Timestamp used to determine whether to append or overwrite.

        Returns:
            None
        """
        prediction_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            self.config['data_manager']['real_time_prediction_data_name']
        )
        os.makedirs(os.path.dirname(prediction_path), exist_ok=True)

        # Determine whether to overwrite or append
        if os.path.exists(prediction_path):
            if current_timestamp == pd.to_datetime(self.config['pipeline_runner']['first_timestamp']):
                # Start fresh for first timestamp
                combined_df = df_pred
            else:
                # Append to existing predictions
                existing_pred_df = self.load_data(prediction_path)
                combined_df = pd.concat([existing_pred_df, df_pred], ignore_index=True)
        else:
            # File doesn't exist yet
            combined_df = df_pred

        if 'datetime' in combined_df.columns:
            combined_df = combined_df.copy()
            combined_df['datetime'] = (
                pd.to_datetime(combined_df['datetime'])
                .dt.strftime('%Y-%m-%d %H:%M:%S')
            )

        # Save final DataFrame
        self._write_data(combined_df, prediction_path)

    def load_prod_data(self) -> pd.DataFrame:
        """
        Load the production data (true values) from the configured file, always parsing 'datetime'.
        Returns:
            pd.DataFrame: Loaded production data with 'datetime' parsed.
        """
        prod_data_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            self.config['data_manager']['prod_database_name']
        )
        df = self.load_data(prod_data_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        return df

    def load_prediction_data(self) -> pd.DataFrame:
        """
        Load the real-time prediction data from the configured file, always parsing 'datetime'.
        Returns:
            pd.DataFrame: Loaded prediction data with 'datetime' parsed.
        """
        prediction_path = os.path.join(
            self.config['data_manager']['prod_data_folder'],
            self.config['data_manager']['real_time_prediction_data_name']
        )
        df = self.load_data(prediction_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        return df 
