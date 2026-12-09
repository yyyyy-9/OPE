# 无界面建模与 Zemax 互转指南

这份指南面向第一次使用 OPE 的使用者和 Agent。完整解压后，仅依靠本包即可了解输入结构、搭建光路、运行计算、读取结果和调用已支持的 Zemax 转换。普通计算与纯 Python `.zmx + .AGF` 直接互转（`--engine text` 或默认 `--engine auto` 回退）均**不需要**打开工作台或安装 Zemax 许可证；仅原生 ZOS-API 逐光线对照（`compare` 或 `--engine native`）需要本机 Windows OpticStudio 与有效 ZOS-API 许可。

扩展光源请先运行 `optics.cmd schema source`。实测角度或联合光线 CSV、强度图、角宽定义、功率归一和相干模规则见[扩展光源使用说明](EXTENDED_SOURCE_GUIDE.md)。

## 读取计算和交换结果

`ope_inspect_system` 和 CLI 的 `inspect` 在 `verification_tiers` 与 `quality` 中返回几何状态、能量闭合、采样收敛、路径截断和镀膜交换状态。

导出带镀膜的顺序处方时，可执行 `optics.cmd exchange ope-to-zmx lens.ope.json --engine text --strict --out lens.zmx`（对中间处方 `export-zemax --strict` 同理）。文件先按实时校验结果规范化膜名、在临时路径写出并重开校验通过后再原子提交，不产生额外的旁文件。严格模式遇到吸收、自定义界面相位、任意多层膜/SMM、对象标签与物理量冲突或不在默认 OpticStudio `COATING.DAT` 中的膜名时，返回 `COATING_TRANSFER_LOSS` 与逐面明细（标准无损 `ideal_ar`→`I.99999999`、`AR` 及默认 `COATING.DAT` 的 `I.0 / I.05 / I.50 / I.95 / I.98 / I.99 / I.995` 正常通过）。允许投影导出（去掉 `--strict`）时，有损或未解析记录会自动写入 `.zmx` 内部标准系统备注（`NOTE 0` / `TitleNotes.Notes`），后续仅移交单个 `.zmx` 给下一位 Agent 时，重导与 `inspect` 会继续显示具体受损表面与丢失项并给出 `warn` 评分，直至在 OPE 中修复该表面镀膜。MCP 的 `ope_convert_zmx` 通过 `strict: true` 启用相同行为。

导入外部 `.zmx` 时，仅默认 OpticStudio `COATING.DAT` 中有明确定义的 `COAT` 名称（`AR` 与 `I.0 / I.05 / I.50 / I.95 / I.98 / I.99 / I.995 / I.99999999`）默认激活到实际光学面；未在默认膜库定义的名称（如 `I.6`、`IDEAL_AR` 或自定义厂商膜名）保持未激活并标记 `unresolved`；加 `--no-zmx-coatings` 可关闭自动激活（且保留上游有损溯源告警）。

## 1. 先确定入口和实际能力

以下命令均在含 `optics.cmd` 的整合包根目录执行，路径可以包含中文和空格。不要把网页底部的 `select / set / trace` 交互命令当作操作系统 CLI。

```powershell
.\optics.cmd --version
.\optics.cmd capabilities --summary
.\optics.cmd inspect python_backend/examples/agent_singlet.json --out-dir output/singlet_inspect --force
.\optics.cmd selfcheck --references --app-root . --out output/selfcheck.json --force   # 仅研究版含 validation/；独立版去掉 --references
```

> **新增一站式系统仿真、语义搭建、相干收敛检查与 MCP 支持（推荐优先使用）**：
> - **一键仿真 + 报告 + 无头渲染出图**：`.\optics.cmd inspect <model.json|lens.zmx> --coherence auto --out-dir output/run1 --force`，自动完成几何审计、光线/统一场追迹（支持跨焦散区与任意倾斜面）、顺序像质分析，并直接生成 `report.md`、`dashboard.png`、`layout.png`、`detector_<ID>.png` 与 `performance.png`；若任何探测器接收为 `0` hits，自动附带主光线去向与偏移距离的 **Zero-Hit Ray Diagnostics** 修复建议。
> - **零手算三维欧拉角语义搭建与自动对焦**：`.\optics.cmd add-element model.json --type lens --focal-mm 60 --material N-BK7 --coating ideal_ar --after M1 --spacing-mm 40 --out m2.json` 自动追踪上游实际主光线放置与对准器件，支持逐面镀膜（`ideal_ar` / `scalar` / `multilayer` 2×2 Abeles TMM / `smm`）、楔角（`--wedge-x-deg`）、单向无损内联监测面（`--inline --direction-filter backward`）及曲面相干光栅（`--radius-mm`、`--coherent-grating`）；`.\optics.cmd auto-focus m2.json --detector CCD --out m3.json` 自动定位三维最佳焦点并法向对准。
> - **纯后处理干涉工作台（`interferometry` / `ope_analyze_interferometry`）**：`.\optics.cmd interferometry cavity.zmx --mode sequential_superposition --configs 1,2,3 --out-plot fringes.png` 支持多组态顺序波前共面相干叠加（含 Nyquist 混叠检测）、复振幅 `.npz` 归档导出（`export_npz`）、零重追迹子路径筛选与镀膜重混频（`remix_routes`），以及波数扫频 FTPSI 腔长谱解调（`ftpsi_spectrum`）。
> - **多反射相干路径截断收敛审计**：`.\optics.cmd convergence cavity.ope.json --events 6,10,16 --format markdown`（或在 `inspect` 中加 `--check-convergence`）扫描 `max_events` 检查相干总功率、无源守恒（`P_coh <= P_launched`）、条纹可见度、像元强度 L2 及亮区相位稳定性；每次相干追迹亦自动输出 `truncation_audit` 与 Cauchy-Schwarz 振幅误差界告警。
> - **任意结果单独渲染图像**：`.\optics.cmd render output/run1/trace.json --out output/dashboard.png --force`（或在 `trace` / `performance` / `wave` 加 `--plot`）。
> - **统一场追迹与通道求解器切换**：`--coherence field_trace`（或 `auto`）自动统计内部中继焦点的拓扑 Maslov/Gouy 相移，并在焦点焦散区、孔径边缘菲涅耳衍射及大倾角靶面（突破 `0.1 rad` 限制，支持至 `90°` 正交面）自动切换至 **半解析 Collins/Talanov 相位剥离** 或 **三维矢量角谱重排（ASR）** 算子；`wave` 模块同步支持 `method="asr"`（含 `tilt_deg`、`out_dx_mm`、`<=2048` 网格）与 `method="sa_asm"`，以及 `handoff.mode="asr"|"auto"`。
> - **确定性三维几何与光路顺序健康审计（`audit` / `geometry_sanity`）与多组态 `.zmx` 拆解净化**：`.\optics.cmd audit <model.json|sys.zmx> --format markdown`（以及 `zmx-to-ope`、`inspect`、MCP `ope_convert_zmx` / `ope_audit_geometry` / `ope_inspect_system` 自动内置）无需依赖大模型肉眼判断，直接由确定性代码校验主光线是否落在每个器件的物理有效孔径内、是否存在未声明 `virtual_propagation` 的反向倒退步进（`t < 0`）、顺序面序与三维空间面序是否颠倒，以及是否正确到达探测器。**切勿由大模型手算解析 `.zmx` 坐标**；处理多组态 `.zmx` 时，推荐先用 `.\optics.cmd exchange split-configs multi.zmx --out-dir split_zmx/`（或 MCP `ope_convert_zmx(direction="split_configs")`）将各组态分别导出为**独立单组态 `.zmx` 并自动剔除所有忽略面（`HIDE`/`IGNR`）**（亦可对单个 `.zmx` 单独调用 `exchange strip-ignored` / `direction="strip_ignored"`），再进行单组态转换、顺序波前叠加或 `zmx-to-nonseq --inputs cfg1.zmx,cfg2.zmx,... --detector-placement cavity_inline --ar-upstream`。
> - **原生 STDIO MCP Server（13 工具、安全沙箱边界与紧凑结构化返回）、Skill 与随包完整回归测试**：可直接挂载根目录 `optics-mcp.cmd --workdir <dir>`（或设置环境变量 `OPE_MCP_WORKDIR`，默认锁定当前工作目录且所有写工具默认 `force=false` / 自动派生新文件不覆盖原模型）；`ope_inspect_system` 与 `ope_check_coherent_convergence` 默认返回紧凑结构化 JSON + MCP `structuredContent`（含 0–100 质量评分、`geometry_sanity` 等显式检查状态与结果文件路径，按需读取 `report.md`）；精简技能手册见 [skills/ope-optics/SKILL.md](../skills/ope-optics/SKILL.md)；随包已完整附带 `python_backend/tests/`，解压后可直接运行 `python -m unittest discover -s python_backend/tests -p "test_*.py"` 独立复核全量回归测试。

`optics.cmd` 使用已检查的本机 Python；也可通过环境变量 `OPE_PYTHON` 指定 `python.exe` 的完整路径。普通计算以及默认免 PyTorch 补偿求解（`direct-newton` / `direct-fermat` / `bidirectional`）仅需 NumPy / SciPy；仅自动微分梯度路径（`torch-lbfgs` / `scipy-lbfgs`）另需 CPU PyTorch。安装方法见[项目主页](../README.md)。Python 包安装后，跨平台入口为 `python -m ope_optics`，参数与 `optics.cmd` 相同。

`capabilities` 是当前程序生成的器件、材料和默认参数目录，包含 `types`、`materials`、`source_defaults`、`trace_defaults`、`physical_contract`。建模时读取它，不从历史对话猜字段。`exchange capabilities` 专门报告当前转换格式、必需条件与覆盖范围。二者是不同层的能力说明。

已有文件默认不覆盖；确实要替换时加 `--force`。未指定 `--out` 时，普通操作向 stdout 输出 `{ok,data}`；指定 `--out` 后文件直接保存结果对象。错误看非零退出码及 stderr 的 JSON。`--progress` 输出进度；`--timeout-ms` 设置数值任务限时。

## 2. 一份光学模型，两个调度方式

推荐创建 `ope-optical-model-v1`。工作台保存的 `ope-optical-project-v1` 也能直接计算，程序按照 `active_model_id` 选择其中的模型。

| 模型字段 | 定义与使用 |
|---|---|
| `schema / id / name / units` | 格式、稳定 ID、显示名称和明确单位；单位对象使用共享契约 |
| `mode` | `sequential` 或 `nonsequential`；改变调度，不重建器件 |
| `environment.medium_id` | 环境介质引用 |
| `media` | 按 ID 定义一次材料与色散；多个面引用同一条定义 |
| `illumination` | 光源位置、姿态、束宽、发散、视场、谱权重与采样 |
| `elements` | 实体器件或独立表面；各有 ID、类型、全局位置、姿态和参数 |
| `tracing` | 事件数、最大距离、功率截断、路径上限，以及必要的选定面序 |
| `analysis` | 接收面 ID、STOP ID、像质或扫描设置 |
| `metadata` | 来源、用途及假设；不代替物理输入 |

对角视场，可用 `illumination.fields[i].pupil_aiming="stop"` 令各波长的主光线瞄准 `analysis.stop_id`。直接指定机械偏心时选 `"manual"`。修改波长时，活跃器件所引用材料的折射率表需要共同覆盖新波长。可在工作台材料库里给相应材料增加实测或目录的波长 / 折射率对，再把该波长加入照明。

数据契约为[model_contract.json](../python_backend/src/ope_optics/model_contract.json)，物理说明为[OPTICS_DATA_CONTRACT.md](OPTICS_DATA_CONTRACT.md)。GUI、CLI 和 HTTP 共同使用这些定义。

顺序光路中的独立界面按处方次序传播。非序列按最近有效交点和分支传播。有分光或折返时，要先用非序列 `trace` 取得实际 `routes`，再为顺序模式明确选择路径；仅修改 `mode` 不会替你决定追哪条支路。器件位置、面形和材料不因选择模式而改变。

## 3. 从器件建立输入

两个可直接编辑的模型已经随包提供：

| 输入 | 光路与用途 |
|---|---|
| [agent_singlet.json](../python_backend/examples/agent_singlet.json) | 有限物点 → STOP → 双面厚透镜 → CCD；两个物高，适合顺序追迹、像质与 Zemax 互转 |
| [agent_splitter.json](../python_backend/examples/agent_splitter.json) | 矩形准直束 → 45°功能分光面 → 透射/反射两块 CCD；适合非序列路径与能量检查 |

这些是教学参数，不是采购处方。[build_agent_models.py](../python_backend/examples/build_agent_models.py) 给出完整生成代码，复用 `CATALOG`、`DEFAULTS`、`INTERFACE_DEFAULTS`，不另外实现光学公式。安装后可用所选解释器运行：

```powershell
python python_backend/examples/build_agent_models.py --out-dir output/models
```

直接使用随包 JSON 就不需要运行生成器。可以在代码中复用 `base()`、`component()`、`interface()`、`singlet()` 和 `splitter()`，设置实际物理参数后调用 `normalize()` 检查并保存。

### 坐标、单位与面型

- 位置、厚度、曲率半径、孔径、几何 OPL 用 mm；真空波长用 nm；谱宽及扫描偏移用 pm。
- `position_mm` 是器件/面顶点的全局坐标。零姿态下局部 u/v/n 对应全局 X/Y/Z。
- `rotation_deg=[Rx,Ry,Rz]` 为主动旋转，矩阵 `Rz @ Ry @ Rx`；器件局部坐标乘此矩阵再加位置。
- 孔径 `width_mm / height_mm` 表示全宽；圆形的宽高均为直径。它不同于 Zemax 的半口径。
- 透镜前表面顶点为器件位置，后表面由厚度沿局部法线生成。可用 `geometry` 读取生成后的每个面及其 ID，不把同一实体的前后面分别随意移动。
- 旋转对称面、柱面与自由曲面以 `profile`（`conic` / `cylinder_u` / `cylinder_v` / `zernike` / `grid_sag`）、曲率半径 R、圆锥系数 k、偶次系数数组表示。`asphere=[A4,A6,A8,...]`，A4/A6/A8 单位分别为 mm⁻³/mm⁻⁵/mm⁻⁷；Zernike 面叠加 `zernike_coeff_mm`（支持 `zernike_indexing="fringe"|"noll"|"osa"` 与 `zernike_radius_mm`）；实测面形/热变形导入使用 `grid_sag={nx, ny, dx_mm, dy_mm, z_mm}`（双三次 Hermite 样条插值）。平面用 `radius_mm=0`。
- 实体 `plate` 与 `lens` 支持 `wedge_x_deg` / `wedge_y_deg`（后表面绕局部 u/v 轴的楔角，适用于微小楔角 Fizeau 标准具、平行平板检验与倾斜后表面透镜），`prism` 支持 `0.001°–179.9°` 任意顶角楔镜。
- 材料库 `media` 除常数/目录/离散谱表外，支持**单轴双折射晶体**（`model="birefringent"`，含 `no`、`ne`、`optic_axis` 与自动 o/e 本征偏振分裂及坡印廷空间走离 Walk-off）以及**梯度折射率 / 热透镜介质**（`model="grin"`，含 `grin_profile={nr2, nr4, nx2, ny2, nz1, nz2, steps}` 四阶 Sharma RK4 曲线积分）；界面与分光镜亦支持外部散射矩阵法（SMM）复振幅表导入（`smm_coating={angles_deg, r_s, r_p, t_s, t_p}`）。
- 波前补偿与性能复算共享光阑和照明。默认 `pupil_scope=illuminated`，需要全瞳设计时指定 `full`。将 `compensated_model` 传给 `performance` 即可沿用设置。比较结果前核对 `fields[].sampling`、波长和参考点。双向固定目标指标与主光线参考的区别见 [API](../API.md)。
- 面向通用多视场光瞳波前与自由曲面主动补偿，`.\optics.cmd compensate model.json [--method direct-newton|direct-fermat|bidirectional|torch-lbfgs|scipy-lbfgs] [--field-index 0] --options-file comp_opts.json` 与工作台、MCP（`ope_compensate_wavefront`）**默认使用免 PyTorch 的单调下降高斯-牛顿重追迹（`direct-newton`）**，同时支持一步费马直算（`direct-fermat`）、单视场精确双向正逆光线追迹（`bidirectional`）以及需 CPU PyTorch 的自动微分逆优化（`torch-lbfgs`/`scipy-lbfgs`，可选 `warm_start=true`）；无论传统顺序文档还是新版物理模型，只要传入 `actuator="zernike_sag"` / `surface_id` / `zernike_terms` 等参数均统一走通用波前补偿求解器（`ope_optics.wavefront_compensation`），并在两种执行器（`phase` 与 `zernike_sag`）下都返回可直接复追迹的 `compensated_model`。
- 独立面 `type=interface` 的 `parameters` 使用 `geometry / aperture / interaction / detector`。例如折射作用引用 `medium_before / medium_after`，光栅使用 `kind=grating` 与 `grating_mode=reflection|transmission`。

物理面形与光学作用是共享状态；“球面折射”“透射光栅”等界面类型是便于编辑的组合。不要为了顺序/非序列再定义两套玻璃或两套相同面形。

### 器件怎样选

| 需要的作用 | 器件类型或接口 |
|---|---|
| 有厚度的透镜、平板、棱镜 | `lens / plate / prism`；实际表面折射 |
| 反射镜、分光、光阑、遮挡 | `mirror / splitter / stop / block` |
| 基于光栅方程的方向变化 | `grating`，或独立 `interface` 的 grating 作用；明确模式、级次、刻线密度与介质 |
| 接收位置和像元累积 | `detector`，或独立面的 detector 作用 |
| 理想薄透镜、微透镜、无焦组 | `thin_lens / mla / ideal_group`；功能近似需记录 |
| 角度散射、FP 透射 | `diffuser / fp`；角/功率模型 |
| 独立非球面、相位作用 | `interface` 的面形或相位参数 |

完整参数及默认值以 `capabilities.json` 为准。实体玻璃优先设置 `parameters.medium_id` 引用 `media`；独立面引用前后介质。色散材料支持的波段与模型要对应实际波长；常数 n 不会自动产生色差。

### 照明与取样

有限物点用 `kind=point`，例如教程中的六角环 `sampling=hexapolar`、`rings=6`、`cone_half_angle_rad=0.04`。有限宽度准直束用 `kind=finite`，设置截面、`samples_x/y` 和发散全角；几何发散单位为 mrad。

视场 `offset_mm` 是全局物点/束中心偏移，`tilt_deg=[Rx,Ry]` 在源局部框架旋转，另可指定 `roll_deg`。实际方向为：

```text
direction = R_source @ R_field @ [0,0,1]
```

源姿态为零时，X–Z 内向 +X 倾斜 10° 可写 `tilt_deg=[0,10]`；Y–Z 内向 +Y 倾斜 10° 写 `[-10,0]`。不要把这对旋转角直接复制成 Zemax 的两轴方向角；转换器会根据实际单位方向换算。

显式谱表使用 `wavelengths_nm` 和 `wavelength_weights`，优先于中心波长/高斯谱设置。改变只含一个波长的教程时，应同时更新谱表与 `lambda_nm`，或者明确改成高斯取样。视场和谱权重是数值积分权重，不是光子统计。

## 4. 可直接执行的一条工作流程

```powershell
# 检查输入，并保存规范化后的可编辑模型
.\optics.cmd validate python_backend/examples/agent_singlet.json --out output/singlet.model.json

# 先查实际表面、位置、姿态和 ID
.\optics.cmd geometry output/singlet.model.json --out output/singlet.geometry.json

# 追迹并保存完整接收点；不是只取画面上的显示射线
.\optics.cmd trace output/singlet.model.json --detail hits --out-dir output/singlet_trace

# 独立设置像质取样。JSON 文件避免 Windows 多层命令行引号问题
.\optics.cmd performance output/singlet.model.json --options-file python_backend/examples/agent_performance_options.json --out output/singlet.performance.json

# 在副本上改前表面曲率；原模型不变
.\optics.cmd patch output/singlet.model.json --set /elements/1/parameters/geometry/radius_mm=80 --out output/singlet_R80.model.json
.\optics.cmd trace output/singlet_R80.model.json --detail hits --out output/singlet_R80.trace.json

# 分光场景使用同一个计算入口
.\optics.cmd trace python_backend/examples/agent_splitter.json --detail full --out-dir output/splitter_trace
```

### 在相机上计算横向剪切的干涉条纹

打开[倾斜镜双束模型](../python_backend/examples/tilted_mirror_interferometer.ope.json)，右侧选择「接收面复振幅」，在「采样 / 参考」中选择「全孔径单模相干」并追迹。示例的 633 nm 准直光在分光面直接反射，另一束经过倾斜镜往返。相机为 80 × 10 个像元。示例将最大事件数设为 4，以单独观察这两条路径。

CLI 也能读取工程保存的 Jones 偏振和空间相干设置。以下 PowerShell 命令将其作为运行选项传给求解器。

```powershell
$model = 'python_backend/examples/tilted_mirror_interferometer.ope.json'
$options = (Get-Content -Encoding UTF8 -Raw $model | ConvertFrom-Json).analysis.trace_options
$options | ConvertTo-Json -Depth 8 -Compress | .\optics.cmd trace $model --options-file - --detail summary --out-dir output/interference
.\optics.cmd postprocess output/interference/result.json --format markdown
```

`interference.csv` 中每行对应一个波长和一个物理像元，`u_mm`、`v_mm` 为像元中心，`relative_pixel_power` 为像元积分功率。无有效覆盖的像元保留编号，功率列留空。当启用相干追迹且使用 `--out-dir` 时，还会自动写出二进制复振幅档案 `interference_fields.npz`（或单独运行 `.\optics.cmd export result.json --kind interference_npz --out fields.npz`）：其中不仅保留每条支路（route）的像元中心三维复电场 `(Ex, Ey, Ez)`，还随档保存精确的 **3×3 Gauss-Legendre 像元子点复场**（`quadrature_mode="exact_gauss_3x3"`，超大像元阵列自动回退至局部波矢梯度重构 `gradient_gauss_3x3`），确保 `remix_routes()` 离线重混频与原始 3×3 高斯像元积分保持机器精度一致（相对偏差 `< 1e-12`），可直接用 `.\optics.cmd postprocess fields.npz --format markdown` 进行条纹载频 FFT 节距/倾角提取与相位解调，或在外部 Python 中改镀膜反射率重混频、做多纵模非相干拍频合成而无需重跑几何追迹。顺序模式下亦可在 `tracing.routes` 中显式声明多条往返支路（如 Fizeau 参考面反射 + 被检件前后表面反射），自动按三维矢量 Fresnel 振幅相干叠加。

`--options-file` 接受与 `--options` 相同的运行参数对象，二者互斥。运行选项会补齐默认值并进入结果身份；输入设置和计算设置一同决定结果。`patch` 也支持 JSON Patch 文件，见 [API.md](../API.md)。工程文件先查 `active_model_id` 对应哪一项，再修改 `/models/{index}/...`，不要默认活动模型总在数组第一项。

## 5. 读结果：先回答物理问题

| 结果内容 | 应怎样判断 |
|---|---|
| `counts` | 释放、实际处理、派生分支、接收及因上限截断的数量 |
| `hits` | 实际接收交点；含 `detector_id`、`field_id`、波长、全局 `position_mm`、单位 `direction`、局部 `u_mm/v_mm`、像元与权重 |
| `detectors` | 各接收面数量、相对权重、质心、RMS 与像元累计；多场合并 RMS 不等于某一场像斑 RMS |
| `paths / routes` | 路径和实际表面事件；`full` 用于全部逐段记录，`display` 是分层抽样显示 |
| `budget / warnings` | 截光、逸出、权重终止等；判断预算和是否漏掉所需光路 |
| `execution` | 完整请求、有效选项、SHA-256、后端版本和耗时 |
| `performance.analyses / fields` | 按视场、波长组织的点列、参考波前及性能；同时读取 sampling、conventions、failures 和 warnings |

教程单透镜当前默认释放 254 条，实际到达 CCD 170 条；其余受输入圆锥与 STOP 限制。教程分光场景释放 63 条，两个接收面各 63 个交点，透射权重 0.75、反射权重 0.25。图上显示多少条光线不是验收指标。

`--detail hits` 下的 `rays.csv` 只有表头，因为没有请求路径数据；`hits.csv` 仍包含全部接收点。需要路径请使用 `display` 或 `full`。

Hartmann 等阵列系统还应按真实微透镜入口单元统计覆盖、每单元采样与全局 CCD 落点。总命中数不能代替被照明单元数；把“落点减微透镜中心”的局部图叠加后，也不能当作整块 CCD 图。先明确要的是几何落点、每单元质心、像元积分还是衍射 PSF，再选择操作。

OPL 是累计光程；OPD 需要同一参考球、符号和去项。FP 功率响应/扩散片不会凭空提供相干复振幅；标量波传播使用 `wave` 及其显式复场条件。[复场交接说明](../RAY_WAVE_HANDOFF.md)列出接口状态和适用角度。

## 6. 当前模型 → Zemax → 当前模型

### 一步直转（支持无许可证 `--engine text` 与自动回退 `--engine auto`）

```powershell
# 直接将真实 .zmx（含多组态 --config、CoordinateBreak、楔角与 .AGF 玻璃库）转为 OPE 模型
.\optics.cmd exchange zmx-to-ope input.zmx --config 2 --out output/model.ope.json

# 直接将 OPE 模型写回标准 UTF-16LE .zmx（无 Zemax 许可证时使用 --engine text 或默认 auto）
.\optics.cmd exchange ope-to-zmx output/model.ope.json --out output/rebuilt.zmx
```

### 分步处方校核（有限物点教程）

```powershell
.\optics.cmd exchange from-ope python_backend/examples/agent_singlet.json --out output/lens.exchange.json
.\optics.cmd exchange validate output/lens.exchange.json
.\optics.cmd exchange export-zemax output/lens.exchange.json --out output/lens.zmx
.\optics.cmd exchange import-zemax output/lens.zmx --out output/from_zemax.exchange.json
.\optics.cmd exchange to-ope output/from_zemax.exchange.json --format model --cone-half-angle-rad 0.04 --out output/from_zemax.model.json
.\optics.cmd trace output/from_zemax.model.json --detail hits --out output/from_zemax.trace.json
```

`from-ope` 也直接接受工作台保存的工程 JSON，使用活动模型。STOP 来自 `analysis.stop_id`，也可用 `--stop-id` 显式覆盖，名称必须是 `geometry` 返回的内部表面 ID。`to-ope --format project` 产生可在工作台直接打开的单模型工程。未给 `--format` 时仍输出 `legacy` 顺序处方，兼容已有脚本。

### 无穷远角视场

```powershell
.\optics.cmd exchange to-ope output/infinite.exchange.json --format model --wavelength-nm 546.1 --launch-z-mm -10 --beam-diameter-mm 12 --out output/infinite.model.json
```

这条命令要求输入本来就是无穷远物的 `Angle` 处方；数值是填写形式，需按所用处方选择波长、释放面和束宽。`launch-z-mm` 相对中间处方原点，须在第一面之前，并检查曲面边缘余量；束宽需要足够覆盖希望采样的实际光瞳。有限物点使用明确圆锥半角，无穷远物使用明确束径，转换器不把二者悄悄互换。

### 保留哪些状态

转换沿用原生表面编译器，把实体透镜展开为前后面。保留面序、顶点相对位置、半径、圆锥/偶次项、有限孔径、STOP、声明波长处的 n，以及有限物高或准直方向。独立表面 ID 保留；实体导回时是等价表面处方，不自动恢复原有器件树分组。

OPE 的 Z 原点可任意平移。中间处方以有限物面或无穷远第一面为零，`metadata.ope_global_z_offset_mm` 记录反向偏移。**直接中间 JSON 往返**可恢复 OPE 全局原点；经过独立 ZMX 文件再提取时使用该文件的原生原点，几何相对位置不变。OPE 专用像元数、源抽样、器件树和运行偏好不作为 Zemax 原生处方字段传输。

来自 Zemax 的系统孔径、瞄准策略与场归一化设置在中间处方/附带模板保留；导出时当前几何和视场覆盖旧值。新建 OPE 模型默认按明确 STOP 大小设系统孔径、启用 Real + robust aiming。Zemax 的归一化瞳采样与 OPE 的有限圆锥/束面采样各有定义，因此处方相同不自动表示两边抽到了同一批光线。

一个工作台模型可同时追迹处方的全部波长。无穷远物的常用流程如下，释放面位置和束径取自所用光路。

```powershell
.\optics.cmd exchange to-ope output/from_zemax.exchange.json --format model --all-wavelengths --launch-z-mm -1 --beam-diameter-mm 12 --out output/combined.ope.json
.\optics.cmd trace output/combined.ope.json --detail hits --out output/hits.json
.\optics.cmd postprocess output/hits.json --format markdown
.\optics.cmd exchange from-ope output/combined.ope.json --out output/edited.exchange.json
.\optics.cmd exchange export-zemax output/edited.exchange.json --out output/returned.zmx
```

导入器读取每个波长的材料折射率、谱权重和原生主波长。无穷远角视场的束心取自原生归一化瞳中心光线在释放面上的交点。老交换文件有近轴入瞳位置时采用近轴值，来源记录在 `metadata.import_scope`。同一材料由各面引用，工作台可逐波长编辑折射率。材料表在采样范围内线性插值。带原生玻璃库或模型玻璃定义的材料可直接回写多波长 ZMX。只有离散折射率、又缺少可回写色散定律时，用 `export-zemax --wavelength-nm` 指定单波长。`--all-wavelengths --format project` 仍生成各波长独立模型。

几何命中报告的 `chief_ray.method` 指明代表光线的选法。`launch_pupil_center` 取实际释放的瞳中心样本。`nearest_centroid_proxy` 用于中心光线被裁切、未被采样或旧命中记录缺少标记的情形。相干结果按探测器、波长、像元及同源分支叠加复振幅，独立源样本累加功率。已有光线到达的暗像元参加对比度计算。每个像元的数值是采样光线的相对功率。

### 当前自动转换范围

| 输入类型 | 处理 |
|---|---|
| 顺序透射与 3D 折返系统（Standard / Even Asphere 最高 r16） | 通用转换；支持 `CoordinateBreak`、`MIRROR`、`IgnoreSurface`、`--config` 多组态、3D 位姿与平表面偏心孔径；非零 r2 明确拒绝 |
| 有限物点、无穷远角视场、孔径、STOP、像面（含曲面像面） | 显式映射；导入发射条件由调用者给定；`--wave` / `--all-wavelengths` 支持多波长与 Afocal 像空间 OPD 对照 |
| 负间隔虚传播（含 `virtual_propagation=true` 的出射/反射/探测面） | 保留有符号虚步进与折射/约束逻辑；既支持虚参考面，也支持先虚传播再折射或反射 |
| 非序列分支、光栅、FP、扩散片、MLA、DOE | 可以在 OPE 支持的模型内计算；当前通用 Zemax 转换不覆盖（不替用理想面） |

零级折返 Hartmann 等专用验证代码与这个通用入口是不同范围。增加一个 OPE 器件，不会自动让它获得 Zemax 编码；应按真实原生对象实现并验证转换后再扩展能力目录。

## 7. 怎样证明转换和计算保持一致

`export-zemax` 在临时路径创建原生模型、保存、重开、读回并核对处方后原子提交目标 `.zmx`。原生读取先复制源文件到隔离目录，使用本次创建的独立应用；不直接编辑使用者打开的模型。

```powershell
# 重新调用原生 Zemax，取其实际发射状态，逐面与 Python 对照
.\optics.cmd exchange compare output/lens.zmx --grid 9 --rim 0 --out output/native_comparison.json

# 不启动 Zemax：对已保存的 compare 原生对照快照执行离线复核
.\optics.cmd exchange recheck output/native_comparison.json --out output/native_recheck.json
```

`compare` 的“通过”指声明样本、介质和参考条件下逐面坐标、方向、接收判断、OPL 与公共参考 OPD 对上；光瞳重采样及不同像质算法另有各自的验证。`recheck` 会先校验原生证据的 SHA-256，不把当前求解器生成的数据当作独立标准。

在安装本机 OpticStudio 时，可对 `agent_singlet.json` 导出的 `.zmx` 直接运行 `exchange compare` 验证有限物点与倾斜准直光束的逐面坐标、方向、几何 OPL 与公共参考球 OPD 一致性。

## 8. Python / Agent 的交付方式

```python
import json
from pathlib import Path
from ope_optics.api import execute
from ope_optics.interchange import from_ope
from ope_optics.exchange_model import to_model

model = json.loads(Path('python_backend/examples/agent_singlet.json').read_text(encoding='utf-8'))
trace = execute('trace', model, {'detail': 'hits'})
exchange = from_ope(model)
restored = to_model(exchange, cone_half_angle_rad=0.04)
assert trace['counts']['received'] == 170
```

外部 Agent 最少交付：**模型 JSON、有效运行设置、原始结果 JSON、所需 CSV/图，以及结果解释**。解释应回答采用什么输入/方法、哪些光路到达何处、数值支持什么结论、当前参数和模型范围是什么。保留来源和假设，开发调试日志不作为交付依赖。

可直接复制给另一项目的任务入口：

> 先读 `docs/AGENT_QUICKSTART.md`，或直接运行 `optics.cmd guide --format markdown`、`optics.cmd capabilities --summary` 与 `optics.cmd exchange capabilities`。从 `optics.cmd examples <id> --format model`（如 `singlet` / `folded_mirror` / `splitter` / `grating_littrow`）或生成脚本建立 `ope-optical-model-v1`，用 `patch --set /elements/@ID/...` 按 ID 安全改参。依次运行 `validate`、`geometry`、`trace`，并用 `optics.cmd postprocess <result.json> --format markdown|json|csv` 提取预算平衡、分视场/波长主光线、R50/R80/R95、干涉对比度与 route。若需要 Zemax，用 `exchange import-zemax --config N` / `to-ope --format model --all-wavelengths` / `compare --config N --wave W`，保留原输入、运行选项、结果与来源。不要用显示抽样数代替实际接收数。

进一步查阅：[实现原理与适用边界](PRINCIPLES.md) · [CLI/HTTP 参数](../API.md) · [物理状态约定](OPTICS_DATA_CONTRACT.md) · [工作台架构](ARCHITECTURE.md)。
