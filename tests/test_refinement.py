import itertools

import numpy as np

from ms_chirplet import (
    DecompositionConfig,
    SparseChirpletDecomposer,
    make_paper_signal,
    refine_harmonic_instantaneous_frequencies,
    true_instantaneous_frequencies,
)


def test_harmonic_refinement_improves_paper_if_fit() -> None:
    """确认论文模型 IF 精修能显著降低时频曲线误差。"""
    fs = 200.0

    # 使用固定随机种子，保证测试结果可复现。
    t, noisy, _clean, _components = make_paper_signal(fs=fs, n_samples=1024, snr_db=5.0, seed=7)
    true_freqs = true_instantaneous_frequencies(t)

    # 使用论文仿真入口中的同一组调优参数。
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
        residual_energy_fraction=0.3869,
        min_components=3,
        max_components=3,
        smoothness_penalty=1e-2,
    )
    raw = SparseChirpletDecomposer(config).decompose(noisy)
    refined = refine_harmonic_instantaneous_frequencies(raw, t)

    # 原始 chirplet IF 是分段线性曲线，仍有可见锯齿；精修后应贴近真实光滑 IF。
    assert _best_mean_rmse(raw, true_freqs) > 0.5
    assert _best_mean_rmse(refined, true_freqs) < 0.2


def _best_mean_rmse(result, true_freqs: list[np.ndarray]) -> float:
    """在所有分量排列中寻找最小平均 RMSE。

    分解器提取分量的顺序不固定，因此测试不能假设 component 1 一定对应
    true IF 1。这里枚举所有排列，取最公平的最小误差。
    """
    best = np.inf
    for permutation in itertools.permutations(range(len(true_freqs))):
        errors = []
        for comp_index, target_index in enumerate(permutation):
            freq = result.components[comp_index].instantaneous_frequency
            valid = ~np.isnan(freq)

            # 只在 IF 有效的位置计算误差；未覆盖的位置是 NaN。
            errors.append(
                float(np.sqrt(np.mean((freq[valid] - true_freqs[target_index][valid]) ** 2)))
            )
        best = min(best, float(np.mean(errors)))
    return best
