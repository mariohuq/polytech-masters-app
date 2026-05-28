from typing import Literal, NamedTuple
import numpy as np
from pydantic import ConfigDict, NaiveDatetime, RootModel
from numpy.typing import NDArray
import pydantic
import pydantic_numpy.typing as pnd

AlertKind = Literal["out-of-bound", "spike", "glitch", "anomaly"]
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
    kind: AlertKind


# class AlertAdapter(RootModel[Alert]):
#     model_config = ConfigDict(from_attributes=True)


class Observation(NamedTuple):
    """
    """
    timestamp: Timestamp
    sensor_names: list[str]
    values: NDArray[SensorValue] # ndim=1, shape=(len(sensor_names),)


class GroundTruthMarkSchema(pydantic.BaseModel):
    sensor: str
    kind: AlertKind


class ObservationSchema(pydantic.BaseModel):
    timestamp: Timestamp
    sensor_names: list[str]
    values: pnd.NpNDArray
    ground_truth: list[GroundTruthMarkSchema] | None = None


class Window(NamedTuple):
    timestamps: list[Timestamp]
    sensor_names: list[str]
    values: NDArray[SensorValue]  # ndim=2, shape=(len(timestamps), len(sensor_names))

