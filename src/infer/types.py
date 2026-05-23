import abc
from typing import Any, AsyncIterable, Iterable, Self

import numpy as np
from numpy.typing import NDArray

from data import Alert, Observation, SensorValue, Window




class Filter(abc.ABC):
    """
    Фильтр потока алертов
    """

    @abc.abstractmethod
    def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        """Отфильтровать из потока алертов лишние, например, дублирующие"""
        pass

class Buffer(abc.ABC):
    @abc.abstractmethod
    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Window]:
        pass


class Detect(abc.ABC):
    @abc.abstractmethod
    def __call__(self, data: Window) -> Iterable[Alert]:
        pass


class Infer(abc.ABC):
    """Сервис инференса"""
    
    @abc.abstractmethod
    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Alert]:
        """Принимает поток данных, возвращает поток алертов"""
        pass


class Detector(abc.ABC):
    @abc.abstractmethod
    def fit(self, X:NDArray[SensorValue]) -> Self:
        pass
    
    @abc.abstractmethod
    def predict(self, X: NDArray[SensorValue]) -> NDArray[np.int8]:
        pass


class Transformer(abc.ABC):
    @abc.abstractmethod
    def transform(self, X: NDArray[SensorValue]) -> NDArray[SensorValue]:
        pass


class DetectorRegistry(abc.ABC):
    @abc.abstractmethod
    def get_current_model(self) -> Detect:
        pass

