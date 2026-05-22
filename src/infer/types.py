import abc
from typing import Any, AsyncIterable, AsyncIterator, Callable, Iterable, TypeVar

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
        """Принимает батч данных, возвращает поток алертов"""
        pass


class Detector(abc.ABC):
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


class ModelManager:
    """Управляющий класс (Registry) для динамической смены моделей"""
    
    def __init__(self, initial_model: Infer):
        self._current_model = initial_model

    def get_model(self) -> Infer:
        return self._current_model

    def switch_model(self, new_model: Infer):
        self._current_model = new_model