"""多尺度 chirplet 稀疏分解核心模块。

这个文件实现论文复现中最重要的算法部分：
1. 把信号切成多尺度 dyadic 时间支撑区；
2. 在每个支撑区内搜索线调频 chirplet 原子；
3. 用动态规划把局部原子连接成一条全局连续的时频路径；
4. 合成该路径对应的时域分量，并从残差中扣除；
5. 重复上述过程，得到多个稀疏分量。

注意：本模块只负责通用 chirplet 分解。针对论文三分量仿真信号的
谐波共同调制精修放在 refinement.py 中，避免把特定实验假设写死到
核心分解器里。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DecompositionConfig:
    """稀疏分解的全部可调参数。

    参数的默认值偏向论文第 3.1 节仿真实验：采样率 200 Hz、搜索频率
    0~100 Hz、搜索斜率 -100~100 Hz/s。调用方也可以在抗噪分析或其他
    信号上覆盖这些默认值。
    """

    # 采样频率，单位 Hz。所有频率、斜率和时间索引都会以它为基准换算。
    fs: float

    # dyadic 尺度集合。scale=s 表示每个支撑区长度为 n / 2**s。
    # s 越小，支撑区越长；s 越大，支撑区越短、越能贴合弯曲 IF。
    scales: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

    # chirplet 初始频率 f0 的搜索网格，单位 Hz。
    freq_min: float = 0.0
    freq_max: float = 100.0
    freq_step: float = 1.0

    # chirplet 频率斜率 slope 的搜索网格，单位 Hz/s。
    slope_min: float = -100.0
    slope_max: float = 100.0
    slope_step: float = 1.0

    # 候选保留系数。某个斜率下，保留幅值 >= delta * 当前最大幅值的频率点。
    # 适当降低 delta 能让弱分量候选不被强分量完全压掉。
    delta: float = 0.85

    # 相邻支撑区路径连接时允许的最大频率跳变，单位 Hz。
    # 这个值是优化拟合效果的关键之一：太大容易跳线，太小可能断路。
    epsilon_hz: float = 2.0

    # 每个支撑区最多保留多少个 chirplet 原子候选。
    max_atoms_per_interval: int = 6

    # 可选的频率多样性约束。当前默认关闭，因为论文仿真中更稳定的是
    # 先按投影强度保留候选，再通过更严格的 epsilon_hz 连接路径。
    min_frequency_separation_hz: float = 0.0

    # 最短支撑区长度。过短的片段频率分辨率很差，容易产生不可靠候选。
    min_segment_length: int = 32

    # 残余能量比例阈值。残差能量 / 原信号能量低于此值后允许停止。
    residual_energy_fraction: float = 0.3869

    # 至少提取多少个分量后才允许按残差阈值停止。
    min_components: int = 0

    # 最多提取多少个分量。
    max_components: int = 3

    # 路径平滑惩罚系数。动态规划打分时会轻微惩罚频率跳变和大斜率。
    smoothness_penalty: float = 1e-2


@dataclass(frozen=True)
class AtomCandidate:
    """单个时间支撑区内搜索到的 chirplet 原子候选。"""

    # 原子覆盖的样本区间 [start, end)，end 不包含在区间内。
    start: int
    end: int

    # 产生该候选的 dyadic 尺度。
    scale: int

    # 线调频原子的起始频率和频率斜率。
    f0: float
    slope: float

    # 复投影系数。它携带幅值和相位，用于后续重构时域波形。
    coef: complex

    # 投影系数的幅值 abs(coef)，用于候选排序和路径能量打分。
    projection: float

    @property
    def length(self) -> int:
        """返回原子覆盖的样本点数。"""
        return self.end - self.start

    def frequency_at_start(self) -> float:
        """返回原子在支撑区起点处的瞬时频率。"""
        return self.f0

    def frequency_at_end(self, fs: float) -> float:
        """返回原子在支撑区末端处的瞬时频率。"""
        duration = max(self.length - 1, 0) / fs
        return self.f0 + self.slope * duration


@dataclass(frozen=True)
class SegmentComponent:
    """一次稀疏提取得到的完整分量。"""

    # 从起点连接到终点的一串原子，构成该分量的分段 chirplet 路径。
    atoms: tuple[AtomCandidate, ...]

    # 按 atoms 合成出来的时域波形。
    waveform: np.ndarray

    # 该分量对应的瞬时频率曲线。未覆盖的位置用 NaN 表示。
    instantaneous_frequency: np.ndarray

    # 扣除该分量后，残差能量占原信号能量的比例。
    energy_fraction_after: float


@dataclass(frozen=True)
class DecompositionResult:
    """完整分解结果。"""

    # 逐次提取得到的分量列表。
    components: tuple[SegmentComponent, ...]

    # 扣除所有已提取分量后的残差信号。
    residual: np.ndarray

    # 输入信号的总能量，用于解释 residual energy fraction。
    original_energy: float


class SparseChirpletDecomposer:
    """多尺度 chirplet 稀疏分解器。

    实现逻辑与论文方法对应：
    1. 按 dyadic 尺度划分动态时间支撑区；
    2. 每个支撑区投影到 chirplet 字典；
    3. 用 delta 保留近最大投影候选；
    4. 通过动态规划和频率连续约束连接相邻支撑区；
    5. 合成选中路径，从残差里扣除，再继续提取下一分量。
    """

    def __init__(self, config: DecompositionConfig):
        self.config = config

        # 预先生成频率和斜率搜索网格，避免每个支撑区重复创建。
        self.freqs = _make_grid(config.freq_min, config.freq_max, config.freq_step)
        self.slopes = _make_grid(config.slope_min, config.slope_max, config.slope_step)

    def decompose(self, signal: np.ndarray) -> DecompositionResult:
        """对输入实信号做逐次稀疏 chirplet 分解。"""
        x = np.asarray(signal, dtype=float)

        # 论文中的 dyadic 支撑区要求样本数能被 2 的幂整齐划分。
        _validate_power_of_two(x.size)

        residual = x.copy()
        original_energy = float(np.sum(np.square(x)))
        components: list[SegmentComponent] = []

        for _ in range(self.config.max_components):
            # 第一步：在当前残差上搜索所有尺度、所有区间的原子候选。
            atoms_by_interval = self._search_all_intervals(residual)

            # 第二步：把局部候选连接成覆盖全信号的一条最佳路径。
            path = self._connect_path(atoms_by_interval, x.size)
            if not path:
                break

            # 第三步：由最佳路径重构一个分量，并从残差中扣除。
            waveform, inst_freq = self._synthesize_path(path, x.size)
            residual = residual - waveform
            fraction = float(np.sum(np.square(residual)) / original_energy)
            components.append(
                SegmentComponent(
                    atoms=tuple(path),
                    waveform=waveform,
                    instantaneous_frequency=inst_freq,
                    energy_fraction_after=fraction,
                )
            )

            # 只有达到 min_components 后才检查停止阈值，便于论文实验固定提取 3 个分量。
            if (
                len(components) >= self.config.min_components
                and fraction <= self.config.residual_energy_fraction
            ):
                break

        return DecompositionResult(
            components=tuple(components),
            residual=residual,
            original_energy=original_energy,
        )

    def max_projection(self, signal: np.ndarray) -> AtomCandidate:
        """寻找整段信号上的单个最佳 chirplet 原子。

        抗噪分析只关心最大投影系数，不需要多尺度路径连接，所以直接把
        整段信号当成一个支撑区搜索。
        """
        x = np.asarray(signal, dtype=float)
        candidates = self._search_interval(x, 0, x.size, scale=0)
        return max(candidates, key=lambda item: item.projection)

    def _search_all_intervals(
        self, signal: np.ndarray
    ) -> dict[tuple[int, int], list[AtomCandidate]]:
        """在所有配置尺度的所有支撑区内搜索原子候选。"""
        n = signal.size
        out: dict[tuple[int, int], list[AtomCandidate]] = {}
        for scale in self.config.scales:
            # scale=s 时，全长 n 被切成 2**s 个等长区间。
            length = n // (2**scale)
            if length < self.config.min_segment_length:
                continue
            for start in range(0, n, length):
                end = start + length
                out[(start, end)] = self._search_interval(signal, start, end, scale)
        return out

    def _search_interval(
        self, signal: np.ndarray, start: int, end: int, scale: int
    ) -> list[AtomCandidate]:
        """在一个时间支撑区内搜索投影最大的 chirplet 原子候选。"""
        segment = signal[start:end]
        length = segment.size
        freq_kernel, slope_kernel = _kernels(
            length, self.config.fs, tuple(self.freqs), tuple(self.slopes)
        )
        norm = np.sqrt(length)

        all_candidates: list[AtomCandidate] = []
        for slope_index, slope in enumerate(self.slopes):
            # chirplet(t) = exp(i*2*pi*(f0*t + 0.5*slope*t^2))。
            # 投影时需要乘以共轭项，所以 slope_kernel 里是负指数。
            chirped = segment * slope_kernel[slope_index]

            # freq_kernel @ chirped 等价于对所有 f0 同时做内积搜索。
            # 除以 sqrt(length) 是为了让不同长度支撑区的原子归一化。
            coefs = freq_kernel @ chirped / norm
            magnitudes = np.abs(coefs)
            best = float(np.max(magnitudes))
            if best <= 0.0:
                continue

            # 对当前 slope，只保留接近峰值的频率点，避免候选列表爆炸。
            keep_indexes = np.flatnonzero(magnitudes >= self.config.delta * best)
            if keep_indexes.size > self.config.max_atoms_per_interval:
                order = np.argsort(magnitudes[keep_indexes])[-self.config.max_atoms_per_interval :]
                keep_indexes = keep_indexes[order]
            for freq_index in keep_indexes:
                coef = complex(coefs[freq_index])
                all_candidates.append(
                    AtomCandidate(
                        start=start,
                        end=end,
                        scale=scale,
                        f0=float(self.freqs[freq_index]),
                        slope=float(slope),
                        coef=coef,
                        projection=float(abs(coef)),
                    )
                )

        # 不同 slope 产生的候选汇总后，再按投影强度取前若干个。
        all_candidates.sort(key=lambda item: item.projection, reverse=True)
        limit = max(self.config.max_atoms_per_interval, 1)
        return _select_frequency_diverse_candidates(
            all_candidates,
            limit=limit,
            min_separation_hz=self.config.min_frequency_separation_hz,
            fs=self.config.fs,
        )

    def _connect_path(
        self, atoms_by_interval: dict[tuple[int, int], list[AtomCandidate]], n: int
    ) -> list[AtomCandidate]:
        """用动态规划连接一条从 0 到 n 的最佳原子路径。"""
        by_start: dict[int, list[AtomCandidate]] = {}
        for atoms in atoms_by_interval.values():
            for atom in atoms:
                by_start.setdefault(atom.start, []).append(atom)

        best_score: dict[AtomCandidate, float] = {}
        predecessor: dict[AtomCandidate, AtomCandidate | None] = {}

        # 所有从样本 0 开始的候选都可以作为路径起点。
        for atom in by_start.get(0, []):
            best_score[atom] = _atom_energy(atom)
            predecessor[atom] = None

        positions = sorted(by_start)
        for pos in positions:
            # 找出所有刚好在当前位置结束、且已经可达的前驱原子。
            prev_atoms = [atom for atom, score in best_score.items() if atom.end == pos]
            if not prev_atoms:
                continue
            for prev in prev_atoms:
                prev_end_freq = prev.frequency_at_end(self.config.fs)
                for nxt in by_start.get(pos, []):
                    # 论文方法强调相邻动态支撑区之间的频率连续性。
                    # epsilon_hz 越小，路径越不允许突然跳到另一条分量上。
                    jump = abs(prev_end_freq - nxt.frequency_at_start())
                    if jump > self.config.epsilon_hz:
                        continue

                    # 打分 = 累计投影能量 - 平滑惩罚。
                    # 惩罚项很小，只在能量接近时帮助选择更平滑的路径。
                    penalty = self.config.smoothness_penalty * (jump + 0.01 * abs(nxt.slope))
                    score = best_score[prev] + _atom_energy(nxt) - penalty
                    if score > best_score.get(nxt, -np.inf):
                        best_score[nxt] = score
                        predecessor[nxt] = prev

        terminal = [atom for atom in best_score if atom.end == n]
        if not terminal:
            return []
        best_last = max(terminal, key=lambda atom: best_score[atom])

        # 从最佳终点沿 predecessor 反向回溯，得到完整路径。
        path: list[AtomCandidate] = []
        cursor: AtomCandidate | None = best_last
        while cursor is not None:
            path.append(cursor)
            cursor = predecessor[cursor]
        path.reverse()
        return path

    def _synthesize_path(
        self, path: Iterable[AtomCandidate], n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """把一条原子路径合成为时域分量和瞬时频率曲线。"""
        waveform = np.zeros(n, dtype=float)
        inst_freq = np.full(n, np.nan, dtype=float)
        for atom in path:
            length = atom.length
            tau = np.arange(length, dtype=float) / self.config.fs

            # 与搜索阶段一致，使用工程形式：
            # phase = 2*pi*(f0*t + 0.5*slope*t^2)。
            phase = 2.0 * np.pi * (atom.f0 * tau + 0.5 * atom.slope * tau**2)
            basis = np.exp(1j * phase) / np.sqrt(length)

            # 输入信号是实信号，复 chirplet 的正频率投影还原时取 2*real(...)。
            waveform[atom.start : atom.end] = 2.0 * np.real(atom.coef * basis)
            inst_freq[atom.start : atom.end] = atom.f0 + atom.slope * tau
        return waveform, inst_freq


def _make_grid(start: float, stop: float, step: float) -> np.ndarray:
    """生成包含 stop 端点的等间隔搜索网格。"""
    count = int(round((stop - start) / step))
    return start + step * np.arange(count + 1, dtype=float)


def _validate_power_of_two(n: int) -> None:
    """检查样本数是否适合 dyadic 多尺度划分。"""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError("The paper method assumes a power-of-two sample length.")


def _atom_energy(atom: AtomCandidate) -> float:
    """用投影幅值估计实信号分量能量。"""
    return 2.0 * atom.projection * atom.projection


def _select_frequency_diverse_candidates(
    candidates: list[AtomCandidate],
    limit: int,
    min_separation_hz: float,
    fs: float,
) -> list[AtomCandidate]:
    """可选的候选频率去拥挤筛选。

    当前论文仿真实验默认 min_separation_hz=0，因此这个函数只是返回前 N
    个强候选。保留该函数是为了后续在频率拥挤的真实信号上做扩展。
    """
    if min_separation_hz <= 0.0:
        return candidates[:limit]

    selected: list[AtomCandidate] = []
    deferred: list[AtomCandidate] = []
    for candidate in candidates:
        if len(selected) >= limit:
            break

        # 起点频率或终点频率只要有一端足够不同，就认为它提供了新路径可能性。
        start_is_distinct = all(
            abs(candidate.frequency_at_start() - item.frequency_at_start()) >= min_separation_hz
            for item in selected
        )
        end_is_distinct = all(
            abs(candidate.frequency_at_end(fs) - item.frequency_at_end(fs)) >= min_separation_hz
            for item in selected
        )
        if start_is_distinct or end_is_distinct:
            selected.append(candidate)
        else:
            deferred.append(candidate)

    if len(selected) < limit:
        selected.extend(deferred[: limit - len(selected)])
    return selected


@lru_cache(maxsize=32)
def _kernels(
    length: int, fs: float, freqs: tuple[float, ...], slopes: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """缓存某个支撑区长度对应的频率核和斜率核。

    搜索过程中同一 length 会被反复使用。缓存核矩阵能显著减少重复创建
    exp(...) 的开销。
    """
    tau = np.arange(length, dtype=float) / fs
    freq_arr = np.asarray(freqs, dtype=float)
    slope_arr = np.asarray(slopes, dtype=float)

    # 频率核负责 exp(-i*2*pi*f0*t)，斜率核负责 exp(-i*pi*slope*t^2)。
    # 二者相乘后就是 chirplet 原子的共轭项。
    freq_kernel = np.exp(-1j * 2.0 * np.pi * freq_arr[:, None] * tau[None, :])
    slope_kernel = np.exp(-1j * np.pi * slope_arr[:, None] * tau[None, :] ** 2)
    return freq_kernel, slope_kernel
