import asyncio
import threading
from collections import defaultdict, deque
from typing import AsyncIterable, AsyncIterator, Callable, Iterable, TypeVar, get_args

import numpy as np
from pandas import Timestamp

from data import Alert, AlertKind, Observation, Window
from infer.types import Buffer, Detect, Detector, Filter, Infer, Transformer, DetectorRegistry

T = TypeVar('T')
U = TypeVar('U')


class DummyFilter(Filter):
    """Filter that passes all alerts through unchanged"""
    
    async def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        async for alert in alerts:
            yield alert


class DummyBuffer(Buffer):
    """Buffer that creates windows of size 1 (each observation becomes its own window)"""
    
    async def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Window]:
        async for obs in data:
            yield Window(
                timestamps=[obs.timestamp],
                sensor_names=obs.sensor_names,
                values=obs.values.reshape(1, -1)  # shape (1, n_sensors)
            )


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


class DummyRegistry(DetectorRegistry):
    def __init__(self, m):
        self.m = m
    def get_current_model(self):
        return self.m


class PklDetectRegistry(DetectorRegistry):
    """Реестр с одним загруженным Detect (горячая замена через set_detect)."""

    def __init__(self, detect: Detect, *, model_id: int | None = None):
        self._lock = threading.Lock()
        self._detect = detect
        self._model_id = model_id

    def set_detect(self, detect: Detect, *, model_id: int | None = None) -> None:
        if isinstance(detect, CompositeDetect):
            detect.is_fitted = False
            detect._call_count = 0
        with self._lock:
            self._detect = detect
            if model_id is not None:
                self._model_id = model_id

    def get_current_model(self) -> Detect:
        with self._lock:
            return self._detect

    @property
    def model_id(self) -> int | None:
        with self._lock:
            return self._model_id


def _flatmap(fn: Callable[[T], Iterable[U]], inp: AsyncIterable[T]) -> AsyncIterable[U]:
    """
    Helper
    """
    
    async def generator() -> AsyncIterator[U]:
        async for item in inp:
            for result in fn(item):
                yield result
    return generator()


def _flatmap_in_executor(
    fn: Callable[[T], Iterable[U]], inp: AsyncIterable[T]
) -> AsyncIterable[U]:
    """Sync fn в thread pool — не блокирует event loop (WebSocket, стрим)."""

    async def generator() -> AsyncIterator[U]:
        async for item in inp:
            results = await asyncio.to_thread(lambda i=item: list(fn(i)))
            for result in results:
                yield result

    return generator()


class Inferist(Infer):
    """
    Composes abstract types into one inference stream processor
    """
    def __init__(
        self,
        buffer: Buffer,
        registry: DetectorRegistry,
        a_filter: Filter,
        *,
        use_executor: bool = False,
    ):
        self.buffer = buffer
        self.registry = registry
        self.filter = a_filter
        self.use_executor = use_executor


    def __call__(self, data: AsyncIterable[Observation]) -> AsyncIterable[Alert]:
        buffers: AsyncIterable[Window] = self.buffer(data)
        detector = lambda x: self.registry.get_current_model()(x)
        if self.use_executor:
            alerts: AsyncIterable[Alert] = _flatmap_in_executor(detector, buffers)
        else:
            alerts = _flatmap(detector, buffers)
        return self.filter(alerts)


class FixedSizeBuffer(Buffer):
    """
    Sliding window buffer

    TODO window dim - seconds
    """
    
    def __init__(self, window_size: int, stride: int=1):
        assert window_size >= 1, f"window_size must be >= 1, got {window_size}"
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
    """
    Detect that spams alerts from several Detectors
    """
    
    def __init__(
        self,
        transformer: Transformer,
        models: dict[AlertKind, Detector],
        *,
        refit_every: int = 20,
        emit_last_n: int = 1,
    ):
        self.transformer = transformer
        self.models = models
        self.refit_every = max(1, int(refit_every))
        self.emit_last_n = max(1, int(emit_last_n))
        self._call_count = 0
        self.is_fitted = False

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "refit_every"):
            self.refit_every = 20
        if not hasattr(self, "emit_last_n"):
            self.emit_last_n = 1
        if not hasattr(self, "_call_count"):
            self._call_count = 0

    def _should_refit(self) -> bool:
        if not self.is_fitted:
            return True
        return (self._call_count - 1) % self.refit_every == 0

    def __call__(self, data: Window) -> Iterable[Alert]:
        self._call_count += 1
        transformed = self.transformer.transform(data.values)
        if self._should_refit():
            for model in self.models.values():
                model.fit(transformed)
            self.is_fitted = True
        n_rows = transformed.shape[0]
        start_i = max(0, n_rows - self.emit_last_n)
        for kind, model in self.models.items():
            y_pred = model.predict(transformed) # (times_n, sensors_m) -> (times_n, sensors_m)
            for i in range(start_i, len(data.timestamps)):
                ts = data.timestamps[i]
                for j, sensor in enumerate(data.sensor_names):
                    if y_pred[i, j]:
                        yield Alert(ts, sensor, kind)


class DuplicatesFilter(Filter):
    """
    Removes complete duplicates from alert stream
    """
    
    def __init__(self, window_size_seconds):
        """
        Minimal window_size is W - S - 1, where
        W is window size of detector, S is its stride
        """
        
        self.window_size = window_size_seconds
        
    async def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        # alerts that are identical are merged together.
        # we know that alerts are produced via sliding window with stride>0.
        # we should use sliding window BY TIMESTAMPS too
        # we should emit alerts as soon as possible (so we should remember which we had emmited)
        # alerts of different kinds (with same sensor and ts) are merged together (alert.kind is a set)
        
        # Maps timestamp -> { sensor_name -> set(AlertKind) }
        buffer = defaultdict(lambda: defaultdict(set))
        # Tracks what has already been emitted to avoid double-firing
        yielded_history = defaultdict(lambda: defaultdict(set))
        
        # Double-ended queue keeping timestamps strictly ordered chronologically
        ts_queue = deque()

        async for a in alerts:
            ts = a.timestamp
            
            # Track the timestamp in our deque if it's the first time we see it
            if ts not in buffer:
                ts_queue.append(ts)

            # Accumulate incoming alert kinds
            buffer[ts][a.sensorname].add(a.kind)

            # Diff against history and emit changes immediately
            current_kinds = buffer[ts][a.sensorname]
            already_yielded = yielded_history[ts][a.sensorname]
            new_kinds = current_kinds - already_yielded

            if len(new_kinds) > 1:
                print(new_kinds)

            for k in new_kinds:
                yield Alert(ts, a.sensorname, k)
                yielded_history[ts][a.sensorname].add(k)

            # Slide the window
            # Drop expired elements from the front of the deque
            # Since elements are ordered, we stop looking the moment the oldest item is still valid.
            while ts_queue and (ts - ts_queue[0]).total_seconds() > self.window_size:
                expired_ts = ts_queue.popleft()
                del buffer[expired_ts]
                del yielded_history[expired_ts]


class AlertFatigueFilter(Filter):
    """
    leaves only first occurence of continuous series of alerts with same kind and sensor.

    if that series is bigger that window_size then emit one more 
    """
    
    def __init__(self, window_size_seconds: float):
        self.window_size = window_size_seconds
        
        # State tracking maps: (sensor, kind) -> value
        # Stores the timestamp of the immediate previous alert in the active series
        self.last_ts: dict[tuple[str, AlertKind], Timestamp] = {}
        # Stores the total accumulated duration (seconds) of the current continuous series
        self.series_duration: dict[tuple[str, AlertKind], float] = {}

    async def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        async for a in alerts:
            ts = a.timestamp
            sensor = a.sensorname
            
            # Since your upstream guarantees one kind per incoming alert object:
            kind = a.kind
            key = (sensor, kind)

            if key not in self.last_ts:
                # Case: Brand new series discovery
                self.last_ts[key] = ts
                self.series_duration[key] = 0.0
                yield a
                continue
            
            time_delta = (ts - self.last_ts[key]).total_seconds()
            if time_delta > self.window_size:
                # Case: A gap occurred that broke the sequence. 
                # Treat this as a fresh series kick-off.
                self.last_ts[key] = ts
                self.series_duration[key] = 0.0
                yield a
                continue
                
            # Case: The alert continues the ongoing sequence
            self.series_duration[key] += time_delta
            self.last_ts[key] = ts

            # If the continuous chain exceeds our max allowed window size, 
            # fire an extra reminder alert and reset the duration counter
            if self.series_duration[key] >= self.window_size:
                yield a
                self.series_duration[key] = 0.0

class ChainFilter(Filter):
    """
    Applies passed filters one-by-one
    """
    def __init__(self, *filters):
        self.filters = filters

    def __call__(self, alerts: AsyncIterable[Alert]) -> AsyncIterable[Alert]:
        stream = alerts
        for f in self.filters:
            stream = f(stream)
        return stream