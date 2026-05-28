import abc
from typing import Any, NamedTuple, Optional


class Model(NamedTuple):
    id: int
    loop_id: int
    ui_name: str
    model_class: str
    hyperparams: dict[str, Any]
    blob_model_pkl: bytes


class Sensor(NamedTuple):
    id_str: str
    ui_name: str
    low: float | None = None
    high: float | None = None


class AnomalyRow(NamedTuple):
    id: int
    loop_id: int
    model_id: int | None
    sensor_id: str
    timestamp: str
    kind_str: str


class Loop(NamedTuple):
    id: int
    ui_name: str
    source_uri: str
    alert_uri: str
    source_params: dict[str, Any]
    infer_config: dict[str, Any]
    is_hidden: bool
    current_model: Optional[Model]
    sensors: list[Sensor]
    models: list[Model]
    created_at: str | None = None


class LoopRepository(abc.ABC):
    @abc.abstractmethod
    def create_loop(
        self,
        ui_name: str,
        sensors: list[Sensor],
        source_uri: str,
        alert_uri: str,
        source_params: dict[str, Any],
        infer_config: dict[str, Any],
    ) -> Loop:
        pass

    @abc.abstractmethod
    def remove_loop(self, loop_id: int) -> None:
        pass

    @abc.abstractmethod
    def get_loops(self) -> list[Loop]:
        pass

    @abc.abstractmethod
    def get_loop(self, loop_id: int) -> Loop | None:
        pass

    @abc.abstractmethod
    def add_model(
        self,
        loop_id: int,
        ui_name: str,
        model_class: str,
        hyperparams: dict[str, Any],
        blob_model_pkl: bytes,
    ) -> Model:
        pass

    @abc.abstractmethod
    def remove_model(self, model_id: int) -> None:
        pass

    @abc.abstractmethod
    def set_current_model(self, loop_id: int, model_id: int) -> None:
        pass

    @abc.abstractmethod
    def update_loop_infer_config(self, loop_id: int, infer_config: dict[str, Any]) -> Loop:
        pass

    @abc.abstractmethod
    def update_model(
        self,
        model_id: int,
        hyperparams: dict[str, Any],
        blob_model_pkl: bytes,
    ) -> Model:
        pass

    @abc.abstractmethod
    def save_anomaly(
        self,
        loop_id: int,
        model_id: int | None,
        sensor_id: str,
        kind_str: str,
        timestamp: str | None = None,
    ) -> None:
        pass

    @abc.abstractmethod
    def list_anomalies(
        self, loop_id: int, hours: int = 24, limit: int = 50
    ) -> list[AnomalyRow]:
        pass
