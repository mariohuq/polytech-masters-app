import pytest
from datetime import datetime, timedelta
from collections import deque
import numpy as np

from data import Observation
from infer.implementation import FixedSizeBuffer


@pytest.fixture
def observations_10():
    """Create 10 sequential observations"""
    base_time = datetime(2024, 1, 1, 10, 0, 0)
    observations = []
    for i in range(10):
        obs = Observation(
            timestamp=base_time + timedelta(seconds=i),
            sensor_names=["sensor"],
            values=np.array([float(i)], dtype=np.float32)
        )
        observations.append(obs)
    return observations


def async_iterable_from_list(items):
    async def generator():
        for item in items:
            yield item
    return generator()


@pytest.mark.asyncio
async def test_stride_1_overlapping(observations_10):
    """Test stride=1 (maximum overlap)"""
    buffer = FixedSizeBuffer(window_size=3, stride=1)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=1:
    # Should yield 8 windows: [0-2], [1-3], [2-4], [3-5], [4-6], [5-7], [6-8], [7-9]
    assert len(windows) == 8
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[1:4]]
    assert windows[2].timestamps == [obs.timestamp for obs in observations_10[2:5]]
    assert windows[-1].timestamps == [obs.timestamp for obs in observations_10[7:10]]
    
    # Verify each window has correct shape
    for window in windows:
        assert window.values.shape == (3, 1)


@pytest.mark.asyncio
async def test_stride_2_skip_one(observations_10):
    """Test stride=2 (skip 1 observation between windows)"""
    buffer = FixedSizeBuffer(window_size=3, stride=2)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=2:
    # Should yield 4 windows: [0-2], [2-4], [4-6], [6-8]
    assert len(windows) == 4
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[2:5]]
    assert windows[2].timestamps == [obs.timestamp for obs in observations_10[4:7]]
    assert windows[3].timestamps == [obs.timestamp for obs in observations_10[6:9]]
    
    # Verify no overlap between start of next window and end of previous
    # Window 1 ends at index 2, Window 2 starts at index 2 (adjacent)
    assert windows[0].timestamps[-1] == observations_10[2].timestamp
    assert windows[1].timestamps[0] == observations_10[2].timestamp


@pytest.mark.asyncio
async def test_stride_3_non_overlapping(observations_10):
    """Test stride=3 (no overlap, exactly window_size)"""
    buffer = FixedSizeBuffer(window_size=3, stride=3)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=3:
    # Should yield 3 windows: [0-2], [3-5], [6-8]
    # Last observation (index 9) is dropped (partial window)
    assert len(windows) == 3
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[3:6]]
    assert windows[2].timestamps == [obs.timestamp for obs in observations_10[6:9]]
    
    # Verify no overlap and no gap
    assert windows[0].timestamps[-1] == observations_10[2].timestamp
    assert windows[1].timestamps[0] == observations_10[3].timestamp  # Gap of 1 index
    
    # Gap between windows is stride - window_size = 0 (adjacent but not overlapping)


@pytest.mark.asyncio
async def test_stride_4_gap_one(observations_10):
    """Test stride=4 (gap of 1 observation between windows)"""
    buffer = FixedSizeBuffer(window_size=3, stride=4)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=4:
    # Should yield 2 windows: [0-2], [4-6]
    assert len(windows) == 2
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[4:7]]
    
    # Verify gap of 1 observation (index 3 is skipped)
    assert windows[0].timestamps[-1] == observations_10[2].timestamp
    assert windows[1].timestamps[0] == observations_10[4].timestamp
    # Index 3 is skipped
    assert observations_10[3].timestamp not in windows[1].timestamps


@pytest.mark.asyncio
async def test_stride_5_gap_two(observations_10):
    """Test stride=5 (gap of 2 observations between windows)"""
    buffer = FixedSizeBuffer(window_size=3, stride=5)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=5:
    # Should yield 2 windows: [0-2], [5-7]
    assert len(windows) == 2
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[5:8]]
    
    # Verify gap of 2 observations (indices 3 and 4 are skipped)
    assert windows[0].timestamps[-1] == observations_10[2].timestamp
    assert windows[1].timestamps[0] == observations_10[5].timestamp
    assert observations_10[3].timestamp not in windows[1].timestamps
    assert observations_10[4].timestamp not in windows[1].timestamps


@pytest.mark.asyncio
async def test_stride_6_gap_three(observations_10):
    """Test stride=6 (gap of 3 observations between windows)"""
    buffer = FixedSizeBuffer(window_size=3, stride=6)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=3, stride=6:
    # Should yield 1 window: [0-2] only (next would start at 6, end at 8, which exists)
    assert len(windows) == 2  # Actually [0-2] and [6-8]
    
    # Check window boundaries
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[6:9]]


@pytest.mark.asyncio
async def test_stride_equal_window_size(observations_10):
    """Test stride = window_size (non-overlapping)"""
    buffer = FixedSizeBuffer(window_size=4, stride=4)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=4, stride=4:
    # Should yield 2 windows: [0-3], [4-7]
    assert len(windows) == 2
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:4]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[4:8]]
    
    # No overlap, no gap
    assert windows[0].timestamps[-1] == observations_10[3].timestamp
    assert windows[1].timestamps[0] == observations_10[4].timestamp


@pytest.mark.asyncio
async def test_stride_less_than_window_size(observations_10):
    """Test stride < window_size (overlapping)"""
    buffer = FixedSizeBuffer(window_size=5, stride=2)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=5, stride=2:
    # Should yield 3 windows: [0-4], [2-6], [4-8]
    assert len(windows) == 3
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:5]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[2:7]]
    assert windows[2].timestamps == [obs.timestamp for obs in observations_10[4:9]]
    
    # Verify overlap
    assert windows[0].timestamps[2] == windows[1].timestamps[0]  # index 2 overlaps
    assert windows[1].timestamps[2] == windows[2].timestamps[0]  # index 4 overlaps


@pytest.mark.asyncio
async def test_stride_greater_than_window_size_large_gap(observations_10):
    """Test stride > window_size with large gap"""
    buffer = FixedSizeBuffer(window_size=2, stride=5)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # With 10 observations, window_size=2, stride=5:
    # Should yield 2 windows: [0-1], [5-6]
    assert len(windows) == 2
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:2]]
    assert windows[1].timestamps == [obs.timestamp for obs in observations_10[5:7]]
    
    # Gap of 3 observations (indices 2,3,4 are skipped)
    assert windows[0].timestamps[-1] == observations_10[1].timestamp
    assert windows[1].timestamps[0] == observations_10[5].timestamp


@pytest.mark.asyncio
async def test_stride_extreme_large(observations_10):
    """Test stride much larger than dataset"""
    buffer = FixedSizeBuffer(window_size=3, stride=20)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # Should yield only first window
    assert len(windows) == 1
    assert windows[0].timestamps == [obs.timestamp for obs in observations_10[0:3]]


@pytest.mark.asyncio
async def test_stride_zero_or_negative():
    """Test invalid stride values"""
    with pytest.raises(ValueError, match="stride must be >= 1"):
        FixedSizeBuffer(window_size=3, stride=0)
    
    with pytest.raises(ValueError, match="stride must be >= 1"):
        FixedSizeBuffer(window_size=3, stride=-1)


@pytest.mark.asyncio
async def test_window_size_one(observations_10):
    """Test edge case: window_size = 1"""
    buffer = FixedSizeBuffer(window_size=1, stride=1)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    # Each observation becomes its own window
    assert len(windows) == 10
    for i, window in enumerate(windows):
        assert len(window.timestamps) == 1
        assert window.timestamps[0] == observations_10[i].timestamp
        assert window.values.shape == (1, 1)


@pytest.mark.asyncio
async def test_stride_one_window_size_one(observations_10):
    """Test stride=1, window_size=1 (identity mapping)"""
    buffer = FixedSizeBuffer(window_size=1, stride=1)
    
    windows = []
    async for window in buffer(async_iterable_from_list(observations_10)):
        windows.append(window)
    
    assert len(windows) == 10
    for i, window in enumerate(windows):
        assert window.values[0][0] == float(i)


@pytest.mark.asyncio
async def test_multiple_sensors_stride_variations():
    """Test with multiple sensors across different stride values"""
    base_time = datetime(2024, 1, 1, 10, 0, 0)
    observations = []
    for i in range(8):
        obs = Observation(
            timestamp=base_time + timedelta(seconds=i),
            sensor_names=["temp", "pressure", "humidity"],
            values=np.array([float(i), float(i*2), float(i*3)], dtype=np.float32)
        )
        observations.append(obs)
    
    # Test different stride values
    test_cases = [
        (3, 1, 6),   # window_size=3, stride=1, expected_windows=6
        (3, 2, 3),   # window_size=3, stride=2, expected_windows=3
        (3, 3, 2),   # window_size=3, stride=3, expected_windows=2
        (3, 6, 1),   # window_size=3, stride=5, expected_windows=1
    ]
    
    for window_size, stride, expected_count in test_cases:
        buffer = FixedSizeBuffer(window_size=window_size, stride=stride)
        windows = []
        async for window in buffer(async_iterable_from_list(observations)):
            windows.append(window)
        
        assert len(windows) == expected_count, f"Failed for stride={stride}"
        
        # Verify each window has correct shape
        for window in windows:
            assert window.values.shape == (window_size, 3)
            assert window.sensor_names == ["temp", "pressure", "humidity"]


@pytest.mark.asyncio
async def test_empty_input():
    """Test with empty input stream"""
    buffer = FixedSizeBuffer(window_size=3, stride=1)
    
    windows = []
    async for window in buffer(async_iterable_from_list([])):
        windows.append(window)
    
    assert len(windows) == 0


@pytest.mark.asyncio
async def test_insufficient_observations():
    """Test with fewer observations than window_size"""
    buffer = FixedSizeBuffer(window_size=5, stride=1)
    few_observations = [
        Observation(
            timestamp=datetime(2024, 1, 1, 10, 0, 0),
            sensor_names=["sensor"],
            values=np.array([1.0], dtype=np.float32)
        )
        for _ in range(3)
    ]
    
    windows = []
    async for window in buffer(async_iterable_from_list(few_observations)):
        windows.append(window)
    
    assert len(windows) == 0  # No complete windows