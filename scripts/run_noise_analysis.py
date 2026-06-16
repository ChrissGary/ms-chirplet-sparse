"""兼容旧用法的抗噪分析脚本入口。

推荐的新入口是安装包后直接运行 `ms-chirplet-noise`。保留这个脚本是为了
让用户仍然可以用 `python scripts/run_noise_analysis.py` 的方式运行。
"""

from __future__ import annotations

from pathlib import Path

from ms_chirplet.cli import run_noise_analysis


def main() -> None:
    """定位项目根目录，并把输出图片写入项目内的 outputs 目录。"""
    project_root = Path(__file__).resolve().parents[1]
    run_noise_analysis(output_dir=project_root / "outputs")


if __name__ == "__main__":
    # 直接执行脚本时进入 main；被 import 时不自动运行实验。
    main()
