import abc
from typing import Any, NamedTuple, Optional


class Model(NamedTuple):
    id: int
    loop_id: int
    ui_name: str
    hyperparams: dict[str, Any]
    blob_model_pkl: bytes

class Sensor(NamedTuple):
    id_str: str
    ui_name: str


class Loop(NamedTuple):
    id: int
    ui_name: str
    source_uri: str
    alert_uri: str
    is_hidden: bool
    current_model: Optional[Model]
    sensors: list[Sensor]  # Fixed list established at Loop creation
    models: list[Model]    # Associated models


class LoopRepository(abc.ABC):
    
    # --- Loop Management ---
    
    @abc.abstractmethod
    def create_loop(
        self, 
        ui_name: str, 
        sensors: list[Sensor],
        source_uri: str,
        alert_uri: str
    ) -> Loop:
        """Creates a new Loop with a fixed list of existing/new sensors."""
        pass

    @abc.abstractmethod
    def remove_loop(self, loop_id: int) -> None:
        """Removes a loop. Associated models and sensor assignments are handled safely."""
        pass

    @abc.abstractmethod
    def get_loops(self) -> list[Loop]:
        """Retrieves all loops along with their populated sensors and models."""
        pass

    # --- Model Management ---

    @abc.abstractmethod
    def add_model(
        self,
        loop_id: int, 
        ui_name: str, 
        hyperparams: dict[str, Any], 
        blob_model_pkl: bytes
    ) -> Model:
        """Adds a machine learning model (.pkl) linked to a specific loop."""
        pass

    @abc.abstractmethod
    def remove_model(self, model_id: int) -> None:
        """Deletes a specific model by its ID."""
        pass

    @abc.abstractmethod
    def get_models_by_loop(self, loop_id: int) -> list[Model]:
        """Gets all models trained/registered for a specific loop."""
        pass

    @abc.abstractmethod
    def set_current_model(self, loop_id: int, model_id: int) -> None:
        """Sets a specific model ID as the active, current model for the loop."""
        pass