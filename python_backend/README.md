# `ope-optics` · Python 光学计算与互转核心（`0.7.12`）

`ope-optics` 是 Optical Path Explorer 的独立 Python 计算包，提供双模（顺序 / SoA 非序列）三维几何追迹、多层膜偏振相干场与 `.npz` 干涉后处理、任意平面矢量角谱重排（ASR）与高 NA Richards-Wolf 衍射、PyTorch `float64` 可微波前补偿、无许可证 Zemax `.zmx + .AGF` 双向互转，以及 CLI / 本地 HTTP / STDIO MCP 接口。

## 安装

需要 Python 3.11+，NumPy、SciPy 与 Matplotlib（安装核心时自动安装）。

```powershell
# 在仓库根目录执行：
python -m pip install -e ./python_backend

# 可选：启用 PyTorch float64 自动微分波前补偿
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

在 Windows Python 3.13 下，也可在 `python_backend/` 目录执行 `cpu_setup.cmd` 按 `requirements-cpu.lock.txt` 建立本地 `.venv`。

通用波前补偿默认使用 `direct-newton`，无需 PyTorch；`bidirectional` 用于单视场双向求解。`torch-lbfgs` 与 `scipy-lbfgs` 使用可选的 CPU PyTorch。详细参数见 [API](../API.md)。

## 快速验证与命令行入口

```powershell
python -m ope_optics --version
python -m ope_optics selfcheck --references --app-root .
python -m ope_optics inspect python_backend/examples/agent_singlet.json --out-dir output/singlet --force
python -m ope_optics analyze python_backend/examples/sequential_singlet.json --out output/analyze.json --force
python -m ope_optics compensate python_backend/examples/sequential_singlet.json --grid 9 --iterations 15 --method direct-newton --out output/comp.json --force
```

## Python API 示例

```python
import json
from pathlib import Path
from ope_optics import Aperture, Rays, Surface, System, trace
from ope_optics.api import execute

# 1. 底层可微顺序算子（backend='numpy' 或 'torch'）
ap = Aperture(width_mm=25.0, height_mm=25.0)
sys_low = System((
    Surface("front", origin_mm=(0, 0, 40), radius_mm=75.0, n_after=1.5, aperture=ap),
    Surface("back", origin_mm=(0, 0, 45), radius_mm=-75.0, n_before=1.5, aperture=ap),
    Surface("ccd", kind="detector", origin_mm=(0, 0, 120), aperture=ap),
))
out = trace(sys_low, Rays.collimated([[0.0, 0.0], [1.0, 0.0]]), backend="numpy")

# 2. 权威统一物理模型调度（trace / performance / wave / compensate）
model = json.loads(Path("python_backend/examples/agent_singlet.json").read_text(encoding="utf-8"))
perf = execute("performance", model, {"grid_size": 17, "fft_size": 128})
```

## 模块说明与测试

- 核心原理与适用边界：[../docs/PRINCIPLES.md](../docs/PRINCIPLES.md)
- 无界面建模与 `.zmx` 互转指南：[../docs/AGENT_QUICKSTART.md](../docs/AGENT_QUICKSTART.md)
- 顺序可微算子数学约定：[MODEL.md](MODEL.md)
- CLI 与 HTTP 协议说明：[../API.md](../API.md)

运行完整合成回归测试：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s python_backend/tests -p "test_*.py" -v
```

## 许可

Python 核心采用 GPL-3.0-or-later，署名 yyyyy-9。wheel 和源码发行包包含 [LICENSE](LICENSE)、[COPYRIGHT](COPYRIGHT)、[RIGHTS.json](RIGHTS.json) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
