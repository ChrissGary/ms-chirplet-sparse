"""命令行入口与实验编排模块。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import (
    DecompositionConfig,
    SparseChirpletDecomposer,
    add_awgn,
    make_paper_signal,
    refine_harmonic_instantaneous_frequencies,
    true_instantaneous_frequencies,
)
from .plots import plot_noise_analysis, plot_paper_simulation


def run_paper_simulation(
    output_dir: Path,
    fs: float = 200.0,
    n_samples: int = 1024,
    snr_db: float = 5.0,
    seed: int = 7,
) -> None:
    """运行论文第 3.1 节三分量非平稳信号复现实验。"""

    # 生成论文仿真信号：noisy 用于分解，clean_components 用于绘图对照。
    t, noisy, _clean, clean_components = make_paper_signal(
        fs=fs,
        n_samples=n_samples,
        snr_db=snr_db,
        seed=seed,
    )

    # 这组参数是针对当前论文仿真调优后的默认值：
    # - scales=(2,3,4,5)：避免过长支撑区把弯曲 IF 拉成直线；
    # - epsilon_hz=2：减少路径在相邻区间跳到其他分量；
    # - min_components=3：保证三分量都被提取出来。
    config = DecompositionConfig(
        fs=fs,
        scales=(2, 3, 4, 5),
        freq_min=0.0,
        freq_max=100.0,
        freq_step=1.0,
        slope_min=-100.0,
        slope_max=100.0,
        slope_step=1.0,
        delta=0.85,
        epsilon_hz=2.0,
        max_atoms_per_interval=6,
        min_frequency_separation_hz=0.0,
        residual_energy_fraction=0.3869,
        min_components=3,
        max_components=3,
        smoothness_penalty=1e-2,
    )

    decomposer = SparseChirpletDecomposer(config)
    result = decomposer.decompose(noisy)

    # chirplet 路径本身是分段线性 IF。为了复现论文解析曲线，这里再把
    # 三个分量联合投影到“2/3/4 倍共同调制基频”的平滑模型上。
    result = refine_harmonic_instantaneous_frequencies(result, t)

    plot_paper_simulation(
        t=t,
        noisy=noisy,
        clean_components=clean_components,
        true_freqs=true_instantaneous_frequencies(t),
        result=result,
        output_dir=output_dir,
    )

    print("Multi-scale chirplet sparse decomposition")
    print(f"components: {len(result.components)}")
    for index, component in enumerate(result.components, start=1):
        # 打印每个分量的路径复杂度、使用尺度和残差能量，便于快速诊断。
        scales = sorted({atom.scale for atom in component.atoms})
        mean_freq = float(np.nanmean(component.instantaneous_frequency))
        print(
            f"component {index}: atoms={len(component.atoms)}, "
            f"scales={scales}, mean_if={mean_freq:.2f} Hz, "
            f"residual_energy_fraction={component.energy_fraction_after:.4f}"
        )
    print(f"outputs written to: {output_dir}")


def run_noise_analysis(
    output_dir: Path,
    fs: float = 200.0,
    n_samples: int = 256,
    seed: int = 17,
) -> None:
    """运行论文第 3.2 节加噪 chirp 最大投影系数分析。"""

    # 构造一个简单线调频信号：相位为 10*t + 5*t^2，因此 IF 约为 10 + 10*t。
    t = np.arange(n_samples, dtype=float) / fs
    clean = np.cos(2.0 * np.pi * (10.0 * t + 5.0 * t**2))

    # 抗噪分析只需要整段信号上的单原子最大投影，因此只使用 scale=0。
    config = DecompositionConfig(
        fs=fs,
        scales=(0,),
        freq_min=0.0,
        freq_max=40.0,
        freq_step=1.0,
        slope_min=-20.0,
        slope_max=20.0,
        slope_step=1.0,
        delta=1.0,
        max_atoms_per_interval=1,
        max_components=1,
    )
    decomposer = SparseChirpletDecomposer(config)
    rng = np.random.default_rng(seed)
    snr_values = np.arange(-10, 10, 2)

    chirplet_proj: list[float] = []
    noise_proj: list[float] = []
    rows: list[tuple[int, float, float, float, float]] = []

    for snr_db in snr_values:
        # 同一个 SNR 下同时比较“加噪 chirp”和“纯噪声”的最大投影。
        noisy = add_awgn(clean, float(snr_db), rng)
        pure_noise = noisy - clean
        atom_signal = decomposer.max_projection(noisy)
        atom_noise = decomposer.max_projection(pure_noise)
        chirplet_proj.append(atom_signal.projection)
        noise_proj.append(atom_noise.projection)
        rows.append(
            (int(snr_db), atom_signal.projection, atom_noise.projection, atom_signal.f0, atom_signal.slope)
        )

    plot_noise_analysis(snr_values, chirplet_proj, noise_proj, output_dir)

    print("SNR(dB)  signal_proj  noise_proj  best_f0(Hz)  best_slope(Hz/s)")
    for snr_db, signal_proj, pure_proj, f0, slope in rows:
        print(f"{snr_db:>7}  {signal_proj:>11.4f}  {pure_proj:>10.4f}  {f0:>11.1f}  {slope:>16.1f}")
    print(f"outputs written to: {output_dir}")


def run_paper_simulation_cli(argv: list[str] | None = None) -> None:
    """解析命令行参数并运行论文仿真实验。"""
    parser = argparse.ArgumentParser(description="Run the paper simulation reproduction.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    run_paper_simulation(output_dir=args.output_dir, snr_db=args.snr_db, seed=args.seed)


def run_noise_analysis_cli(argv: list[str] | None = None) -> None:
    """解析命令行参数并运行抗噪分析。"""
    parser = argparse.ArgumentParser(description="Run the noisy chirplet projection analysis.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    run_noise_analysis(output_dir=args.output_dir, seed=args.seed)
