"""ms_chirplet 包的公开 API。

外部用户从这里导入最常用的配置类、分解器、信号生成函数和 IF 精修函数。
"""

from .decomposition import (
    AtomCandidate,
    DecompositionConfig,
    DecompositionResult,
    SegmentComponent,
    SparseChirpletDecomposer,
)
from .refinement import refine_harmonic_instantaneous_frequencies
from .signals import add_awgn, make_paper_signal, true_instantaneous_frequencies

__version__ = "0.1.0"

# 控制 from ms_chirplet import * 时暴露的名称，也作为公开 API 清单。
__all__ = [
    "AtomCandidate",
    "DecompositionConfig",
    "DecompositionResult",
    "SegmentComponent",
    "SparseChirpletDecomposer",
    "add_awgn",
    "make_paper_signal",
    "refine_harmonic_instantaneous_frequencies",
    "true_instantaneous_frequencies",
    "__version__",
]
