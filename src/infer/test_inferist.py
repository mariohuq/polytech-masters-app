from infer.implementation import *
from infer.implementation import Inferist
import pytest
from datetime import datetime, timedelta
from typing import AsyncIterator, List
import numpy as np


@pytest.fixture
def dummy_inferist():
    """Create Inferist with dummy components"""
    return Inferist(buffer=DummyBuffer(), registry=DummyRegistry(DummyDetect()), a_filter=DummyFilter())


@pytest.fixture
def sample_observations():
    """Create sample observations for testing"""
    base_time = datetime(2024, 1, 1, 10, 0, 0)
    return [
        Observation(
            timestamp=base_time + timedelta(seconds=i),
            sensor_names=["sensor_1", "sensor_2"],
            values=np.array([float(i), float(i * 2)], dtype=np.float32)
        )
        for i in range(3)
    ]


def async_iterable_from_list(items: List[Observation]) -> AsyncIterator[Observation]:
    """Helper to convert list to async iterable"""
    async def generator():
        for item in items:
            yield item
    return generator()


@pytest.mark.asyncio
async def test_dummy_pipeline_counts(dummy_inferist, sample_observations):
    """Test that pipeline generates correct number of alerts"""
    # Expected: 3 observations × 2 sensors × 4 alert kinds = 24 alerts
    expected_alert_count = len(sample_observations) * 2 * len(get_args(AlertKind))
    
    result_stream = dummy_inferist(async_iterable_from_list(sample_observations))
    
    alerts = []
    async for alert in result_stream:
        alerts.append(alert)
    
    assert len(alerts) == expected_alert_count


@pytest.mark.asyncio
async def test_dummy_pipeline_all_sensors_covered(dummy_inferist, sample_observations):
    """Test that alerts are generated for all sensors"""
    result_stream = dummy_inferist(async_iterable_from_list(sample_observations))
    
    sensors_with_alerts = set()
    async for alert in result_stream:
        sensors_with_alerts.add(alert.sensorname)
    
    expected_sensors = {"sensor_1", "sensor_2"}
    assert sensors_with_alerts == expected_sensors


@pytest.mark.asyncio
async def test_dummy_pipeline_all_alert_kinds_covered(dummy_inferist, sample_observations):
    """Test that all alert kinds are generated"""
    from typing import get_args
    
    result_stream = dummy_inferist(async_iterable_from_list(sample_observations))
    
    alert_kinds_found = set()
    async for alert in result_stream:
        alert_kinds_found.add(alert.kind)
    
    expected_kinds = set(get_args(AlertKind))
    assert alert_kinds_found == expected_kinds


@pytest.mark.asyncio
async def test_dummy_pipeline_timestamps_preserved(dummy_inferist, sample_observations):
    """Test that timestamps from observations are preserved in alerts"""
    result_stream = dummy_inferist(async_iterable_from_list(sample_observations))
    
    alert_timestamps = set()
    async for alert in result_stream:
        alert_timestamps.add(alert.timestamp)
    
    expected_timestamps = {obs.timestamp for obs in sample_observations}
    assert alert_timestamps == expected_timestamps


@pytest.mark.asyncio
async def test_dummy_pipeline_empty_input(dummy_inferist):
    """Test pipeline handles empty input gracefully"""
    result_stream = dummy_inferist(async_iterable_from_list([]))
    
    alerts = []
    async for alert in result_stream:
        alerts.append(alert)
    
    assert len(alerts) == 0


@pytest.mark.asyncio
async def test_dummy_pipeline_single_observation(dummy_inferist):
    """Test pipeline with single observation"""
    inferist = dummy_inferist
    
    observation = Observation(
        timestamp=datetime(2024, 1, 1, 10, 0, 0),
        sensor_names=["temperature"],
        values=np.array([25.5], dtype=np.float32)
    )
    
    result_stream = inferist(async_iterable_from_list([observation]))
    
    alerts = []
    async for alert in result_stream:
        alerts.append(alert)
    
    # 1 observation × 1 sensor × 4 alert kinds = 4 alerts
    assert len(alerts) == 4
    assert all(alert.timestamp == observation.timestamp for alert in alerts)
    assert all(alert.sensorname == "temperature" for alert in alerts)


@pytest.mark.asyncio
async def test_dummy_pipeline_alert_structure(dummy_inferist, sample_observations):
    """Test that each alert has correct structure and types"""
    result_stream = dummy_inferist(async_iterable_from_list(sample_observations))
    
    async for alert in result_stream:
        # Check alert structure
        assert isinstance(alert, Alert)
        assert hasattr(alert, 'timestamp')
        assert hasattr(alert, 'sensorname')
        assert hasattr(alert, 'kind')
        assert isinstance(alert.sensorname, str)
        assert isinstance(alert.kind, str)