"""论文仿真信号与噪声生成模块。"""

from __future__ import annotations

import numpy as np


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """按指定信噪比给信号加入加性白高斯噪声。

    SNR(dB) = 10*log10(signal_power / noise_power)，因此可以由信号平均
    功率反推噪声方差。
    """
    signal_power = float(np.mean(np.square(signal)))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))

    # 高斯噪声均值为 0，标准差为 sqrt(noise_power)。
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def make_paper_signal(
    fs: float = 200.0,
    n_samples: int = 1024,
    snr_db: float | None = 5.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """构造论文第 3.1 节使用的三分量非平稳仿真信号。"""
    t = np.arange(n_samples, dtype=float) / fs

    # 三个分量共享同一个非线性相位 common_phase，只是谐波倍数不同。
    # common_phase 的导数决定共同基频的瞬时频率。
    common_phase = 10.0 * t + 3.0 * np.sin(2.0 * np.pi * 0.25 * t)

    # 论文信号包含 3 倍、4 倍、2 倍三个谐波分量。
    # 后两个分量幅值为 0.5，形成强弱不同的分量提取难度。
    clean_components = [
        np.cos(2.0 * np.pi * 3.0 * common_phase),
        0.5 * np.cos(2.0 * np.pi * 4.0 * common_phase),
        0.5 * np.cos(2.0 * np.pi * 2.0 * common_phase),
    ]
    clean = np.sum(clean_components, axis=0)

    # snr_db=None 时返回无噪声信号，便于做理想信号调试。
    if snr_db is None:
        return t, clean, clean.copy(), clean_components

    rng = np.random.default_rng(seed)
    noisy = add_awgn(clean, snr_db=snr_db, rng=rng)
    return t, noisy, clean, clean_components


def true_instantaneous_frequencies(t: np.ndarray) -> list[np.ndarray]:
    """计算论文三分量信号的真实瞬时频率，单位 Hz。"""

    # common_phase = 10*t + 3*sin(2*pi*0.25*t)
    # d(common_phase)/dt = 10 + 3*(2*pi*0.25)*cos(2*pi*0.25*t)。
    base_if = 10.0 + 3.0 * (2.0 * np.pi * 0.25) * np.cos(2.0 * np.pi * 0.25 * t)

    # 三个真实分量对应 3 倍、4 倍、2 倍共同基频。
    return [3.0 * base_if, 4.0 * base_if, 2.0 * base_if]
