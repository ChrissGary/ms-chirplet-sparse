import numpy as np

from ms_chirplet import add_awgn, make_paper_signal, true_instantaneous_frequencies


def test_make_paper_signal_is_reproducible() -> None:
    """确认固定随机种子时，论文仿真信号可以完全复现。"""
    first = make_paper_signal(n_samples=128, seed=42)
    second = make_paper_signal(n_samples=128, seed=42)

    # 返回值依次是 t、noisy、clean、clean_components。
    assert first[0].shape == (128,)
    assert np.allclose(first[1], second[1])
    assert len(first[3]) == 3


def test_true_instantaneous_frequencies_match_input_shape() -> None:
    """确认真实 IF 函数返回三条与输入时间轴同形状的正频率曲线。"""
    t = np.linspace(0.0, 1.0, 64)
    freqs = true_instantaneous_frequencies(t)

    assert len(freqs) == 3
    assert all(freq.shape == t.shape for freq in freqs)
    assert all(np.all(freq > 0.0) for freq in freqs)


def test_add_awgn_preserves_shape() -> None:
    """确认加噪函数不改变信号形状，并且确实引入扰动。"""
    rng = np.random.default_rng(123)
    signal = np.ones(32)
    noisy = add_awgn(signal, snr_db=10.0, rng=rng)

    assert noisy.shape == signal.shape
    assert not np.allclose(noisy, signal)
