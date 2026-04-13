import pandas as pd
from typing import Dict, Any
from common.utils import load_model

class InferencePipeline:
    """
    A pipeline for making predictions using a trained model.

    This class handles:
    - Loading a trained model
    - Preparing input data for inference
    - Making predictions
    - Post-processing predictions

    Args:
        config (Dict[str, Any]): Configuration dictionary containing inference parameters
    """
    def __init__(self, config: Dict[str, Any]) -> object:
        """
        Initializes the InferencePipeline with configuration data.

        Args:
            config (Dict[str, Any]): Configuration dictionary containing inference parameters
        """
        self.config = config
        self.task_type = self.config.get('training', {}).get('task_type', 'regression').lower()
        self.model = None

    def _get_model(self):
        if self.model is None:
            self.model = load_model(
                base_path=self.config['pipeline_runner']['model_path'],
                task_type=self.task_type
            )
        return self.model

    def run(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Execute the complete inference pipeline.

        This method:
        1. Makes predictions using the loaded model
        2. Gets current timestamp
        3. Passes predictions and timestamp to postprocessing pipeline

        Args:
            x (pd.DataFrame): Input DataFrame containing features for prediction

        Returns:
            pd.DataFrame: The last prediction value from the model
        """
        model = self._get_model()
        model_feature_names = getattr(model, "feature_names_", None)
        if model_feature_names:
            missing_features = [feat for feat in model_feature_names if feat not in x.columns]
            if missing_features:
                raise ValueError(
                    f"Missing features for inference: {missing_features}"
                )
            x = x[model_feature_names].copy()

        # Make prediction
        if self.task_type == 'classification':
            y_pred = model.predict_proba(x)[:, 1]
        else:
            y_pred = model.predict(x)
        # Take the last point prediction only
        return float(y_pred[-1])
