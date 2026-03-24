"""
Dataset class for the imputation model iTransformer.
"""

# License: BSD-3-Clause

from typing import Union

from pypots.imputation.saits.data import DatasetForSAITS
from ..SAITS.data import DatasetForSAITS3B

class DatasetForiTransformer(DatasetForSAITS):
    """Actually iTransformer uses the same data strategy as SAITS, needs MIT for training."""

    def __init__(
        self,
        data: Union[dict, str],
        return_X_ori: bool,
        return_y: bool,
        file_type: str = "hdf5",
        rate: float = 0.2,
    ):
        super().__init__(data, return_X_ori, return_y, file_type, rate)

class DatasetForiTransformer3B(DatasetForSAITS3B):
    """3-branch dataset for iTransformer (reuse SAITS 3B data pipeline)."""
