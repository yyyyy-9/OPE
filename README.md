# Optical Path Explorer (OPE)

Dual-mode (sequential & non-sequential) 3D geometric, wavefront-compensation, coherent-wavefront, and physical-optics simulation workbench with license-free Zemax (`.zmx` + `.AGF`) interchange, differentiable wavefront compensation, and headless CLI / HTTP / MCP automation.

Optical Path Explorer（`v0.10.2-r2.11` · Python 光学核心 `ope-optics 0.7.6`）是一套本机运行的双模光学仿真工作台。器件、表面、共享介质库、三维全局坐标与照明定义只维护一份；顺序像质分析、矢量化非序列追迹、薄膜偏振相干干涉与跨焦散/倾斜面波动衍射共用同一底层物理模型。项目自有代码、文档与合成示例采用 GPL-3.0-or-later 许可，署名 `yyyyy-9`。

![Optical Path Explorer 双模工作台](docs/workbench_2d.png)

## 安装与启动

需要 Python 3.11+，NumPy、SciPy 与 Matplotlib（安装核心时自动安装）；自动微分求解器 `torch-lbfgs` / `scipy-lbfgs` 另需 CPU `torch`；默认直算与双向追迹无需 PyTorch。随包已包含预构建前端 `dist/`，日常使用不需要 Node、Vite、GPU 或商业光学软件许可。

```powershell
# 标准可编辑安装（跨平台）
python -m pip install -e ./python_backend

# 可选：安装 CPU PyTorch 以启用 L-BFGS 自动微分波前补偿
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Windows Python 3.13 环境也可直接运行 `.\python_backend\cpu_setup.cmd` 创建带锁定依赖的本地 `.venv`。

### 四种调用入口

1. **本地交互式 Web 工作台**（仅监听 `127.0.0.1`）：
   Windows 双击 `打开光路.cmd` 或 `启动光路.vbs` 选择解释器启动；或任意平台命令行执行：
   ```powershell
   python -m ope_optics serve --app-root . --port 8765
   ```
2. **命令行 CLI（`optics.cmd` / `python -m ope_optics`）**：
   ```powershell
   .\optics.cmd --version
   .\optics.cmd capabilities --summary
   .\optics.cmd inspect python_backend/examples/agent_singlet.json --coherence auto --out-dir output/demo --force
   .\optics.cmd exchange ope-to-zmx python_backend/examples/agent_singlet.json --engine text --strict --out output/singlet.zmx --force
   ```
3. **Python 编程接口（`ope_optics`）**：
   ```python
   import json
   from pathlib import Path
   from ope_optics.api import execute

   model = json.loads(Path("python_backend/examples/agent_singlet.json").read_text(encoding="utf-8"))
   trace_res = execute("trace", model, {"detail": "hits"})
   perf_res = execute("performance", model, {"grid_size": 33, "fft_size": 256})
   ```
4. **原生 STDIO MCP Server（`optics-mcp.cmd`）**：
   零外部 MCP SDK 依赖，内置工作目录读写沙箱与非破坏性默认输出，向支持 MCP 的客户端暴露 13 个光学建模、几何审计、相干收敛检查与 `.zmx` 互转工具：
   ```powershell
   .\optics-mcp.cmd --workdir ./workspace
   ```

## 核心光学能力

| 领域 | 支持能力 |
| --- | --- |
| **统一三维几何与双模追迹** | 同一 `ope-optical-model-v1` 模型切换顺序面序或 SoA 矢量化非序列分支追迹；支持平面、球面、圆锥曲面、最高 `r16` 偶次非球面、柱面（`cylinder_u`/`v`）、Fringe/Noll/OSA Zernike 自由曲面、双三次 Hermite `grid_sag`、楔板/楔角透镜、三棱镜、平面与曲面相干光栅、单轴双折射晶体（o/e 本征分裂与坡印廷空间走离）及四阶 Sharma RK4 梯度折射率（GRIN）介质 |
| **镀膜、偏振与相干干涉** | 三维横电磁场 Jones 复振幅输运、含全反射相移的精确菲涅耳 s/p 复系数、2×2 Abeles 特征矩阵多层介质/吸收膜、外部散射矩阵（SMM）复振幅表、3×3 Gauss-Legendre 亚像元相干场积分、多反射路径截断无源性与 Cauchy-Schwarz 振幅误差界审计、`.npz` 复场归档零重追迹支路重混频（`remix_routes`）及波数扫频 FTPSI 腔长谱解调 |
| **顺序像质与可微波前补偿** | 多视场/多波长点列、光扇、畸变、场曲/像散、精确出瞳参考球与规范平面光阑 OPD、几何特征函数 OTF 与标量瞳面自相关衍射 MTF、离焦 MTF；基于 PyTorch `float64` L-BFGS 与隐函数微分的内部 Zernike 相位板（`actuator="phase"`）及自由曲面面形（`actuator="zernike_sag"`）多视场波前优化 |
| **跨焦散与任意倾斜面波动衍射** | 显式复场传播（ASM、带限角谱 BLAS、Fresnel、Fraunhofer、半解析二次导引相位剥离 `sa_asm`、任意三维倾角平面角谱重排 `asr`）；统一场追迹（`--coherence field_trace`）自动统计中继焦点拓扑 Maslov/Gouy 相移并在焦散区、硬边孔径与最高 `90°` 倾斜靶面间切换半解析 Collins/Talanov、三维矢量 ASR 及高 NA Debye/Richards-Wolf 矢量衍射 |
| **Zemax `.zmx` / `.AGF` 互转** | 纯 Python 免许可 `--engine text` 与可选本机 ZOS-API `--engine native`；支持 `COORDBRK`、内联 `SCBD`、坐标返回、求解拾取、`MCE` 多组态独立拆解与 `HIDE`/`IGNR` 忽略面剥离、`DIAM=0` 全视场光线包络孔径求解、多组态腔体非序列合并、默认 `COATING.DAT` 膜名核验、`--strict` 镀膜损失门禁与 `NOTE 0` 压缩有损溯源内嵌 |

## 波前补偿

工作台、CLI、Python 和 MCP 共用光阑解析、三维瞳面瞄准、入射状态、照明筛选与波前参考。默认使用不依赖 PyTorch 的 `direct-newton`，支持 `direct-fermat`、单视场 `bidirectional` 及可选的自动微分求解器。

- **实际照明**：按光源空间范围、发散角与器件孔径选取样本，默认启用。
- **全瞳设计**：使用指定瞳域，同时保留器件的实际截光。
- 支持理想相位面与实体 Zernike 自由曲面；可选补偿面、视场、Fringe/Noll/OSA 编号、项数与采样。
- 结果分别记录固定目标与主光线参考的波前、像面点列与直线最短距离，以及逐场有效样本数量。写回模型后可沿同一光学状态复算。

MCP 波前补偿工具统一为 `ope_compensate_wavefront`；使用旧名 `ope_compensate_flexwave` 的客户端需同步更新配置。

单视场双向结果对应该视场设计的相位面；多视场共用一块相位面时使用联合补偿。命令和参数见 [API](API.md)，数学定义见 [原理说明](docs/PRINCIPLES.md)。

## 适用范围与验证边界

- **相干与非相干边界**：普通几何功率射线、扩散片角度抽样与解析 Fabry–Pérot Airy 强度响应不自动携带相干相位；相干叠加需显式传入入射偏振 `jones_uv`，且路径上的光学界面均具有明确定义的复振幅响应。
- **几何光管与波动算子边界**：经典 `spatial_coherence="coherent"` 光管积分限单值无焦散映射及法线夹角 `≤ 0.1 rad` 的平面探测器；跨内部焦散、孔径菲涅耳衍射或大倾角接收面请使用 `spatial_coherence="field_trace"`（或 `"auto"`）。
- **像方孔径角边界**：顺序像质 `performance` 的标量瞳面 FFT 衍射 MTF 采用均匀瞳振幅与局部像面二阶映射，限制像方 `NA ≤ 0.3`；更高 NA 紧聚焦矢量场应通过 `debye_vector_asr`（Richards-Wolf 矢量积分）计算。
- **色散与膜系契约**：内置 Sellmeier 玻璃与离散采样介质严格限制在声明波长区间内插值或求值，禁止跨波段外推；外部 `.zmx` 导入默认仅自动激活标准 `COATING.DAT` 中有明确解析定义的膜名（`AR` 与 `I.0`–`I.99999999`），未知厂商膜名保持未激活并显式标记 `unresolved`。

完整数学公式与数值边界见 [实现原理与适用边界](docs/PRINCIPLES.md)。

## 文档导航

- [实现原理与适用边界](docs/PRINCIPLES.md) — 曲面求交、多层膜相干场、ASR/Richards-Wolf 矢量衍射、可微追迹与 `.zmx` 转换机制
- [无界面建模与 Zemax 互转指南](docs/AGENT_QUICKSTART.md) — CLI 语义搭建、自动对焦、相干收敛检查与 `.zmx` 实操流程
- [CLI / Python / 本机 HTTP API](API.md) — 操作列表、输入选项、输出结构与本地服务限额
- [物理模型与数据契约](docs/OPTICS_DATA_CONTRACT.md) · [执行身份契约](docs/EXECUTION_CONTRACT.md) · [工作台架构](docs/ARCHITECTURE.md)
- [基础几何与功能器件约定](MODEL.md) · [标量复场传播](WAVE_OPTICS.md) · [几何瞳面单向交接](RAY_WAVE_HANDOFF.md)
- [US6317448B1 波长监控教学示例](PATENT_EXAMPLE.md) · [参考文献与材料系数](REFERENCES.md) · [Agent 技能手册](skills/ope-optics/SKILL.md)

## 开发与测试

随包示例与单元测试全部基于项目自有的合成光学处方与解析基准，解压或克隆后可直接独立运行：

```powershell
# 1. 解析解与跨语言协议摘要自检（仅需 NumPy / SciPy）
python -m ope_optics selfcheck --references --app-root .

# 2. 12 题纯仿真 CLI 标准工作流基准验证
python -m ope_optics.agent_eval oracle

# 3. 全量合成回归测试套件
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s python_backend/tests -p "test_*.py" -v
```

前端状态回归可通过 `npm ci` 后执行 `npm run test:frontend` 运行。

前端源码位于 `frontend/`，物理模型结构由 `python_backend/src/ope_optics/model_contract.json` 唯一定义；在安装 Node 20.19+ 开发依赖后可通过 `npm run typecheck` 与 `npm run build` 重新检查和构建 `dist/`。

## 许可

项目自有代码、文档与合成测试夹具采用 [GNU General Public License v3.0 or later](LICENSE)，版权署名 yyyyy-9。分发范围、版权与逐项权利记录见 [LICENSING.md](LICENSING.md)、[COPYRIGHT](COPYRIGHT) 和 [RIGHTS.json](RIGHTS.json)。第三方库及公开专利图件说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
