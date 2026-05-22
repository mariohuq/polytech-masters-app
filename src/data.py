from typing import Literal, NamedTuple
import numpy as np
from pydantic import ConfigDict, NaiveDatetime, RootModel
from numpy.typing import NDArray

AlertKind = Literal["out-of-bound", "spike", "mode-switch", "anomaly"]
"""
"""

Timestamp = NaiveDatetime
"""
"""

SensorName = str

SensorValue = np.float32


class Alert(NamedTuple):
    """
    """
    timestamp: Timestamp
    sensorname: str
    kind: set[AlertKind]


# class AlertAdapter(RootModel[Alert]):
#     model_config = ConfigDict(from_attributes=True)


class Observation(NamedTuple):
    """
    """
    timestamp: Timestamp
    sensor_names: list[str]
    values: NDArray[SensorValue] # ndim=1, shape=(len(sensor_names),)


# class SensorValueAdapter(RootModel[Observation]):
#     model_config = ConfigDict(from_attributes=True)


class Window(NamedTuple):
    timestamps: list[Timestamp]
    sensor_names: list[str]
    values: NDArray[SensorValue]  # ndim=2, shape=(len(timestamps), len(sensor_names))

