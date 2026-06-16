import numpy as np
import pytest

from ms_chirplet import DecompositionConfig, SparseChirpletDecomposer


def test_max_projection_finds_simple_chirp_near_expected_parameters() -> None:
    """确认单原子搜索能找回一个简单 chirp 的频率和斜率。"""
    fs = 64.0
    n_samples = 64
    t = np.arange(n_samples, dtype=float) / fs

    # 构造 IF 线性增长的测试信号：
    # phase = 2*pi*(8*t + 0.5*4*t^2)，因此 f0=8 Hz、slope=4 Hz/s。
    signal = np.cos(2.0 * np.pi * (8.0 * t + 0.5 * 4.0 * t**2))

    config = DecompositionConfig(
        fs=fs,
        scales=(0,),
        freq_min=6.0,
        freq_max=10.0,
        freq_step=1.0,
        slope_min=2.0,
        slope_max=6.0,
        slope_step=1.0,
        delta=1.0,
        max_atoms_per_interval=1,
        max_components=1,
    )
    atom = SparseChirpletDecomposer(config).max_projection(signal)

    # 搜索网格分辨率是 1，因此允许 1 Hz / 1 Hz/s 的误差。
    assert atom.f0 == pytest.approx(8.0, abs=1.0)
    assert atom.slope == pytest.approx(4.0, abs=1.0)
    assert atom.projection > 0.0


def test_decompose_requires_power_of_two_samples() -> None:
    """确认多尺度分解会拒绝非 2 的幂长度信号。"""
    config = DecompositionConfig(
        fs=64.0,
        scales=(0,),
        freq_min=1.0,
        freq_max=2.0,
        slope_min=0.0,
        slope_max=0.0,
    )

    # 63 不能被 dyadic 支撑区整齐划分，因此应抛出 ValueError。
    with pytest.raises(ValueError, match="power-of-two"):
        SparseChirpletDecomposer(config).decompose(np.ones(63))
