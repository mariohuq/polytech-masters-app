from collections import defaultdict, deque
from typing import AsyncIterable, AsyncIterator, Callable, Iterable, TypeVar, get_args

import numpy as np

from data import Alert, AlertKind, Observation, Window
from infer.types import Buffer, Detect, Detector, Filter, Infer, Transformer, DetectorRegistry

T = TypeVar('T')
U = TypeVar('U')


class DummyFilter(Filter):
    """Filter that passes all alerts through unchanged"""
    
    def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        async def generator() -> AsyncIterator[Alert]:
            async for alert in alerts:
                yield alert
        return generator()


class DummyBuffer(Buffer):
    """Buffer that creates windows of size 1 (each observation becomes its own window)"""
    
    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Window]:
        async def generator() -> AsyncIterator[Window]:
            async for obs in data:
                yield Window(
                    timestamps=[obs.timestamp],
                    sensor_names=obs.sensor_names,
                    values=obs.values.reshape(1, -1)  # shape (1, n_sensors)
                )
        return generator()


class DummyDetect(Detect):
    """Detect that spams all alert kinds for each timestamp and each sensor"""
    
    ALERT_KINDS = get_args(AlertKind)
    
    def __call__(self, window: Window) -> Iterable[Alert]:
        for timestamp in window.timestamps:
            for sensor_name in window.sensor_names:
                for kind in self.ALERT_KINDS:
                    yield Alert(
                        timestamp=timestamp,
                        sensorname=sensor_name,
                        kind=kind
                    )


def _flatmap(fn: Callable[[T], Iterable[U]], inp: AsyncIterable[T]) -> AsyncIterable[U]:
    async def generator() -> AsyncIterator[U]:
        async for item in inp:
            for result in fn(item):
                yield result
    return generator()


class Inferist(Infer):

    def __init__(
        self,
        buffer: Buffer,
        registry: DetectorRegistry,
        a_filter: Filter
    ):
        self.buffer = buffer
        self.registry = registry
        self.filter = a_filter


    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Alert]:
        buffers: AsyncIterable[Window] = self.buffer(data)
        detector = lambda x: self.registry.get_current_model()(x)
        alerts: AsyncIterable[Alert] = _flatmap(detector, buffers)
        return self.filter(alerts)


class FixedSizeBuffer(Buffer):
    def __init__(self, window_size: int, stride: int=1):
        assert window_size >= 1
        assert stride >= 1
        
        self.window_size = window_size
        self.stride = stride
    
    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Window]:
        async def generator() -> AsyncIterator[Window]:
            buf = deque(maxlen=self.window_size)
            skip_n = 0
            async for obs in data:
                if skip_n > 0:
                    skip_n -= 1
                    continue
                buf.append(obs)
                
                if len(buf) < self.window_size:
                    continue
            
                # Yield window when buffer is full
                # ASSUME that timestamps are sequential and same freq
                yield self._create_window(buf)
                
                # Slide according to stride
                # Remove (stride - 1) oldest observations if stride > 1
                # For stride = 1, this does nothing (full overlap)
                # For stride = window_size, this clears buffer (no overlap)
                for _ in range(min(self.stride, len(buf))):
                    buf.popleft()
                skip_n = max(0, self.stride - self.window_size)
        
        return generator()
    
    def _create_window(self, observations: Iterable[Observation]) -> Window:
        iterator = iter(observations)
    
        try:
            first_obs = next(iterator)
        except StopIteration:
            raise ValueError("Cannot create window from empty observations")
        
        timestamps = [first_obs.timestamp]
        values_list = [first_obs.values]
        for obs in iterator:
            timestamps.append(obs.timestamp)
            values_list.append(obs.values)
        
        return Window(
            timestamps=timestamps,
            sensor_names=first_obs.sensor_names,
            values=np.stack(values_list, axis=0)
        )


class CompositeDetect(Detect):
    def __init__(self, transformer: Transformer, models: dict[AlertKind, Detector]):
        self.transformer = transformer
        self.models = models

    def __call__(self, data: Window) -> Iterable[Alert]:
        alert_sets = defaultdict(set)
        for k, model in self.models.items():
            y_pred = model.predict(self.transformer.transform(data.values)) # (times_n, sensors_m) -> (times_n, sensors_m)
            for i, ts in enumerate(data.timestamps):
                for j, sensor in enumerate(data.sensor_names):
                    if y_pred[i, j]:
                        alert_sets[(ts, sensor)].add(k)
        return [Alert(ts, sensor, kind) for (ts, sensor), kind in alert_sets.items()]

