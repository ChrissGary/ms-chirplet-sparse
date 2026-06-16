# ms-chirplet-sparse

基于多尺度线调频基的稀疏信号分解 Python 复现项目。

本项目复现论文《一种基于多尺度线调频基的稀疏信号分解方法》的核心算法与仿真实验，重点覆盖多尺度 chirplet 原子搜索、动态时间支撑区连接、逐次稀疏分解，以及加噪线调频信号的最大投影系数分析。

## Features

- 多尺度线调频基函数库：按 dyadic 时间支撑区划分，支持多个尺度。
- 最大投影系数搜索：在频率偏置和频率斜率网格上寻找 chirplet 原子。
- 动态规划路径连接：连接覆盖全时长且不重叠的支撑区，并约束相邻原子的频率连续性。
- 逐次残差分解：每次提取能量最大的分量，从残差中扣除后继续迭代。
- 论文仿真 IF 精修：对三分量 `2/3/4` 倍共同调制模型做最小二乘精修，使输出时频曲线更贴近真实曲线。
- 论文仿真实验脚本：包含第 3.1 节三分量非平稳信号复现和第 3.2 节抗噪分析。
- 标准 Python 包结构：支持 editable install、命令行入口、pytest 测试和 GitHub Actions CI。

## Project Layout

```text
.
├── src/ms_chirplet/          # package source code
│   ├── decomposition.py      # sparse chirplet decomposition core
│   ├── signals.py            # simulation signal generation
│   ├── plots.py              # figure generation helpers
│   ├── refinement.py         # paper-simulation IF refinement
│   └── cli.py                # command-line entry points
├── scripts/                  # compatibility wrappers for experiments
├── tests/                    # pytest test suite
├── .github/workflows/ci.yml  # GitHub Actions test workflow
├── pyproject.toml            # packaging and tool configuration
└── README.md
```

## Installation

建议使用 Python 3.10 或更新版本。

```powershell
cd D:\My_VScode\ms_chirplet_sparse
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

如果只想运行实验而不安装开发依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

## Usage

运行论文第 3.1 节仿真实验：

```powershell
ms-chirplet-paper --output-dir outputs
```

运行论文第 3.2 节抗噪分析：

```powershell
ms-chirplet-noise --output-dir outputs
```

也可以继续使用原来的脚本入口：

```powershell
.\.venv\Scripts\python.exe scripts\run_paper_simulation.py
.\.venv\Scripts\python.exe scripts\run_noise_analysis.py
```

生成的图片默认保存到 `outputs/`。该目录被 `.gitignore` 忽略，适合存放本地复现实验产物；如果要把图放进 GitHub README，建议复制到单独的 `docs/assets/` 目录后再提交。

## Reproduction Parameters

论文第 3.1 节仿真默认参数：

- 采样频率：`200 Hz`
- 采样点数：`1024`
- 信噪比：`5 dB`
- 默认尺度：`2~5`
- 频偏搜索：`0~100 Hz`，分辨率 `1 Hz`
- 频率斜率搜索：`-100~100 Hz/s`，分辨率 `1 Hz/s`
- 保留系数：`delta=0.85`
- 相邻支撑区频率连续阈值：`epsilon_hz=2.0 Hz`
- 残余能量停止阈值：`0.3869`
- 为复现论文图 4~7，默认至少提取 3 个分量后再按残差阈值停止。

论文公式中的线调频基写作 `exp(-i(at + bt^2))`，文中仿真参数按 Hz 和 Hz/s 描述。代码中采用等价工程写法：

```text
atom(t) = exp(i * 2*pi * (f0*t + 0.5*slope*t^2))
IF(t) = f0 + slope*t
```

由于原论文没有给出完整 MATLAB 源码，频率连续阈值、路径平滑惩罚和每个支撑区保留候选数使用了可调的工程化实现。

## Development

运行测试和 lint：

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

构建源码包和 wheel：

```powershell
.\.venv\Scripts\python.exe -m pip install build
.\.venv\Scripts\python.exe -m build
```

## GitHub Publishing Checklist

1. 确认 `README.md`、`LICENSE`、`CHANGELOG.md` 和 `CONTRIBUTING.md` 内容符合你的发布口径。
2. 确认本机已安装并登录 GitHub CLI：

   ```powershell
   git --version
   gh --version
   gh auth status
   ```

3. 初始化仓库并提交：

   ```powershell
   git init
   git add .
   git commit -m "Prepare project for public release"
   ```

4. 在 GitHub 创建空仓库后推送：

   ```powershell
   git branch -M main
   git remote add origin https://github.com/<owner>/ms-chirplet-sparse.git
   git push -u origin main
   ```

5. 打开 GitHub Actions，确认 CI 通过。
6. 创建 release tag：

   ```powershell
   git tag v0.1.0
   git push origin v0.1.0
   ```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
