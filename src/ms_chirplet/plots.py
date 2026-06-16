"""实验图像绘制模块。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .decomposition import DecompositionResult


def plot_paper_simulation(
    t: np.ndarray,
    noisy: np.ndarray,
    clean_components: list[np.ndarray],
    true_freqs: list[np.ndarray],
    result: DecompositionResult,
    output_dir: Path,
) -> None:
    """绘制论文第 3.1 节复现实验相关图像。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 图 1：原始加噪仿真信号。
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    ax.plot(t, noisy, color="#2f5f8f", linewidth=0.9)
    ax.set_title("Original noisy simulation signal")
    ax.set_xlabel("Time / s")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    fig.savefig(output_dir / "figure_02_original_signal.png", dpi=180)
    plt.close(fig)

    # 图 2：真实 IF 与提取 IF 的对比。
    # 注意分解器的提取顺序不一定等于真实分量编号，所以先做误差匹配。
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    matches = _match_components_by_frequency(result, true_freqs)
    component_by_target = {target_index: comp_index for comp_index, target_index in matches.items()}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for target_index, freq in enumerate(true_freqs):
        color = colors[target_index % len(colors)]
        label_index = target_index + 1
        ax.plot(t, freq, "--", color=color, linewidth=1.0, label=f"true IF {label_index}")
        comp_index = component_by_target.get(target_index)
        if comp_index is not None:
            ax.plot(
                t,
                result.components[comp_index].instantaneous_frequency,
                color=color,
                linewidth=1.7,
                alpha=0.9,
                label=f"decomposed IF {label_index}",
            )
    ax.set_title("Time-frequency curves: true vs decomposed")
    ax.set_xlabel("Time / s")
    ax.set_ylabel("Frequency / Hz")
    ax.set_ylim(0, 75)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    fig.savefig(output_dir / "figure_04_time_frequency.png", dpi=180)
    plt.close(fig)

    # 图 3：每个提取分量的时域波形，并叠加最匹配的干净目标分量。
    rows = max(1, len(result.components))
    fig, axes = plt.subplots(rows, 1, figsize=(10, 2.6 * rows), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for index, (axis, component) in enumerate(zip(axes, result.components), start=1):
        axis.plot(t, component.waveform, color="#437f5f", linewidth=0.9, label="decomposed")
        target_index = matches.get(index - 1)
        if target_index is not None:
            axis.plot(
                t,
                clean_components[target_index],
                "--",
                color="#9b4f4f",
                linewidth=0.8,
                label=f"clean target {target_index + 1}",
            )
        axis.set_ylabel(f"c{index}")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time / s")
    fig.savefig(output_dir / "figures_05_07_components.png", dpi=180)
    plt.close(fig)

    # 图 4：最终残差，用来观察还有多少结构化成分没有被提取。
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    ax.plot(t, result.residual, color="#6f5c8f", linewidth=0.9)
    ax.set_title("Residual after sparse chirplet decomposition")
    ax.set_xlabel("Time / s")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    fig.savefig(output_dir / "residual.png", dpi=180)
    plt.close(fig)


def plot_noise_analysis(snr_values: np.ndarray, chirplet_proj: list[float], noise_proj: list[float], output_dir: Path) -> None:
    """绘制论文第 3.2 节抗噪分析中的最大投影系数曲线。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 对比加噪 chirp 和纯噪声在 chirplet 字典上的最大投影。
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(snr_values, chirplet_proj, "o-", label="noisy chirp")
    ax.plot(snr_values, noise_proj, "s-", label="pure noise")
    ax.set_title("Maximum projection coefficient under different SNRs")
    ax.set_xlabel("SNR / dB")
    ax.set_ylabel("max |projection|")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "figure_11_noise_projection.png", dpi=180)
    plt.close(fig)


def _match_components_by_frequency(
    result: DecompositionResult, true_freqs: list[np.ndarray]
) -> dict[int, int]:
    """把提取分量匹配到最接近的真实 IF。

    返回值的键是提取分量索引，值是真实分量索引。这样绘图时可以避免
    因“提取顺序”和“真实编号”不一致造成误读。
    """
    available = set(range(len(true_freqs)))
    matches: dict[int, int] = {}
    for comp_index, component in enumerate(result.components):
        valid = ~np.isnan(component.instantaneous_frequency)
        if not np.any(valid) or not available:
            continue

        # 在尚未匹配的真实曲线中，选择均方误差最小的一条。
        best_target = min(
            available,
            key=lambda target_index: float(
                np.mean((component.instantaneous_frequency[valid] - true_freqs[target_index][valid]) ** 2)
            ),
        )
        matches[comp_index] = best_target
        available.remove(best_target)
    return matches
