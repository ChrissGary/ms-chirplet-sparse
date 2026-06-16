"""论文仿真实验的瞬时频率精修模块。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .decomposition import DecompositionResult


def refine_harmonic_instantaneous_frequencies(
    result: DecompositionResult,
    t: np.ndarray,
    multipliers: tuple[int, ...] = (2, 3, 4),
    modulation_hz: float = 0.25,
) -> DecompositionResult:
    """使用论文仿真信号的谐波共同调制模型精修 IF 曲线。

    chirplet 分解得到的是分段线性的瞬时频率曲线；而论文第 3.1 节的真实
    IF 是三条共享同一个平滑余弦调制基频的谐波曲线。这里不直接使用真实
    IF，而是只利用分解器提取出的 IF 点，反推一个共同基频模型：

        base_if(t) = a + b*cos(2*pi*modulation_hz*t) + c*sin(2*pi*modulation_hz*t)
        component_if_k(t) = multiplier_k * base_if(t)

    这样可以把分段 chirplet 轨迹投影回论文仿真信号的解析模型空间，从而
    消除分段线性近似带来的锯齿误差。
    """
    if len(result.components) != len(multipliers):
        # 分量数量对不上时，无法可靠判断哪个分量对应哪个谐波倍数。
        return result

    # 先按提取 IF 的平均频率排序。均值最低的分量对应最小谐波倍数，
    # 均值最高的分量对应最大谐波倍数。
    component_means = [
        (index, float(np.nanmean(component.instantaneous_frequency)))
        for index, component in enumerate(result.components)
    ]
    component_order = [index for index, _mean in sorted(component_means, key=lambda item: item[1])]
    multiplier_by_component = dict(zip(component_order, sorted(multipliers)))

    design_blocks: list[np.ndarray] = []
    values: list[np.ndarray] = []

    # 共同基频模型的两个周期项。加入 sin 项可以吸收由噪声和分段估计
    # 造成的轻微相位偏移。
    cos_term = np.cos(2.0 * np.pi * modulation_hz * t)
    sin_term = np.sin(2.0 * np.pi * modulation_hz * t)

    for comp_index, component in enumerate(result.components):
        multiplier = multiplier_by_component[comp_index]
        freq = component.instantaneous_frequency
        valid = ~np.isnan(freq)
        if not np.any(valid):
            continue

        # 对第 k 个谐波，设计矩阵要整体乘以 multiplier：
        # y_k = multiplier * [1, cos, sin] @ [a, b, c]。
        base_design = np.column_stack(
            [np.ones(int(np.sum(valid))), cos_term[valid], sin_term[valid]]
        )
        design_blocks.append(multiplier * base_design)
        values.append(freq[valid])

    if not design_blocks:
        return result

    # 把所有分量的 IF 点堆叠成一个联合最小二乘问题，同时估计 a、b、c。
    design = np.vstack(design_blocks)
    target = np.concatenate(values)
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    base_if = coefficients[0] + coefficients[1] * cos_term + coefficients[2] * sin_term

    # dataclass 是 frozen=True，不能原地改；用 replace 生成只替换 IF 的新结果。
    refined_components = []
    for comp_index, component in enumerate(result.components):
        multiplier = multiplier_by_component[comp_index]
        refined_components.append(
            replace(component, instantaneous_frequency=multiplier * base_if)
        )

    return replace(result, components=tuple(refined_components))
