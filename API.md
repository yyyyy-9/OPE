# Python / CLI / 本机 HTTP API

从零建模、物理字段、完整命令和结果判读见[Agent 入门指南](docs/AGENT_QUICKSTART.md)。`capabilities` 返回机器数据契约与文档入口；`exchange capabilities` 返回处方转换能力。

OPE 的工作台、CLI、HTTP 与 Node 兼容入口都使用 `ope_optics.api.execute`，数值采用 CPU float64/complex128。Node 兼容入口 `python-client.cjs` 异步调用同一 Python 执行器。

权威输入为`ope-optical-model-v1`，也可直接提交工作台保存的`ope-optical-project-v1`工程文件，按`active_model_id`计算。工程中的器件、介质、照明与空间坐标不因`mode`改变。旧场景和顺序输入继续兼容；机器结构见`python_backend/src/ope_optics/model_contract.json`。

## 最少依赖与命令

`source`照明定义可用于场景和顺序处方，包含各视场的offset_mm/tilt_deg及离散波长。场景的settings.propagation可选nearest或sequence；sequence必须提供显式surface_id/interaction顺序。`trace`也接受支持范围内的原始顺序处方，通过实体适配复用同一几何，执行记录保留原输入。字段与限制见[数据契约](docs/OPTICS_DATA_CONTRACT.md)。

本机工作台另提供`GET /api/v1/runtime`查看实际Python及Torch CPU能力；`POST /api/v1/runtime/select`在Windows打开固定的环境选择器；`POST /api/v1/model-bridge`只检查处方的实体适配能力。后两者不是任意命令执行接口。数值任务仍走同一个jobs/CLI调度。

配置方式见[快速开始](README.md)。`optics.cmd` 查找 `OPE_PYTHON`、本目录 `.venv-cpu`、`python_backend/.venv`、经实际导入检查的PATH/注册表/Conda Python；不要求Node。直接 Python 用法如下：

```powershell
python -m ope_optics examples
python -m ope_optics examples fp_line --out fp.json
python -m ope_optics validate examples/singlet.json
python -m ope_optics trace examples/singlet.json --detail display --out output/trace.json
python -m ope_optics trace examples/singlet.json --detail full --out-dir output/full
python -m ope_optics scan examples/fp_line.json --out-dir output/scan
python -m ope_optics wave examples/doe.json --plane 1 --out-dir output/wave
python -m ope_optics analyze python_backend/examples/sequential_singlet.json --out output/analysis.json   # 仅研究版含 validation/；独立版可用 python_backend/examples/sequential_singlet.json
python -m ope_optics compensate python_backend/examples/sequential_singlet.json --method direct-newton --grid 9 --out output/inverse.json
python -m ope_optics performance python_backend/examples/refractive_demo.json --options '{"grid_size":33,"fft_size":128}' --out output/performance.json
python -m ope_optics trace my-project.json --out output/project-trace.json
python -m ope_optics export output/trace.json --kind hits --out output/hits.csv
```

`optics.cmd trace ...` 或 `node optics.cjs trace ...` 接收相同场景命令。`--version` 报告 Python 包版本。已有输出默认不覆盖，`--force` 明确替换；`--out` 与 `--out-dir` 互斥。输入 `-` 读取 UTF-8 stdin。场景命令的计算由可取消、限时的同一子进程任务管理器执行；`--timeout-ms` 为 1–3600000，默认 300000。`--progress` 将进度 JSON 写到 stderr。

也可用 `--options-file settings.json` 读取 UTF-8 JSON 运行选项，避免 Windows `.cmd` 对内联 JSON 双引号的二次解析。它与 `--options` 互斥，共用同一选项校验、默认值和 execution 记录。例如：

```powershell
.\optics.cmd performance python_backend/examples/agent_singlet.json --options-file python_backend/examples/agent_performance_options.json --out output/performance.json
```

CLI 参数与 `--options` 使用相同计算协议。重复指定且取值冲突时会拒绝执行。默认补偿算法统一为 `direct-newton`，显式选择 `torch-lbfgs` 或 `scipy-lbfgs` 时需要 PyTorch。

`performance`返回实际取样的点列、光扇、固定瞳 OPD、几何 / 标量衍射 MTF、离焦 MTF、PSF、有效掩模及约定。完整执行记录不依赖GUI；`export --kind performance`输出数值摘要。其FFT与参考瞳范围见[数据契约](docs/OPTICS_DATA_CONTRACT.md)。

`POST /api/v1/model`导入 / 检查输入并返回标准模型、实际几何和表面目录；`POST /api/v1/export`接收完成结果及`kind`输出CSV文本。数值任务通过`POST /api/v1/jobs`提交`{operation,document,options}`。`GET /api/v1/openapi.json`提供当前接口和共享模型结构。`runtime`返回已加载物理契约的SHA-256，工作台据此拒绝不兼容旧服务。

旧 Python `trace --backend --samples` 的专用顺序采样入口改名为 `trace-sequential`；它与空间场景的 `trace` 不再重名。顺序程序接口 `ope_optics.trace(System, Rays, backend=...)` 保留。

## 输入、选项与输出

- `ope-scene-v03`：空间场景；`ope-v03` 文档使用其 scene 字段。
- `ope-wave-v1`：显式复场配置，也可由场景的 wave 字段提供；相干瞳交接必须同时提供完整场景。
- 顺序输入含 `system: ope-sequential-v1`、fields、analysis。旧多模型 `ope-project-v1` 可经工作台导入；当前 `ope-optical-project-v1` 可直接作为 CLI / HTTP 输入，计算活动模型并保留完整工程来源。

长度/位置/OPL 用 mm，真空波长用 nm，扫描偏移和谱宽用 pm，姿态用 degree，几何光源发散用 mrad 全角。字段必须是有限数字或实际 boolean，不接受字符串代替。

| 操作 | 有效选项 | 输出 |
|---|---|---|
| trace | detail=summary/hits/display/full，detector_id，可选 jones_uv 和 spatial_coherence | 权威模型：ope-optical-trace-v1；旧场景：ope-v03 |
| scan | detector_id | ope-scan-v1 |
| wave | detail=field/summary，stop_after=0..阶段数 | ope-wave-result-v1 |
| geometry | 无 | 权威模型：ope-optical-description-v1；旧场景：ope-geometry-v1 |
| validate | 无 | 权威模型：ope-optical-description-v1；旧场景：ope-validation-v1 |
| analyze | 无 | ope-sequential-result-v1 |
| compensate | method（`direct-newton`/`direct-fermat`/`bidirectional`/`torch-lbfgs`/`scipy-lbfgs`）、actuator（`phase`/`zernike_sag`）、surface_id、zernike_terms、zernike_indexing、norm_radius_mm、freeze_piston_tilt、pupil_scope、pupil_fraction、field_index、warm_start、max_iterations、grid_size、regularization | ope-compensation-v1 |
| performance | pupil_scope、pupil_sampling、grid_size、pupil_fraction、fft_size、max_frequency_lp_mm、mtf_frequency_lp_mm、defocus_span_mm、defocus_samples | ope-performance-v1 |

`trace` 默认 display。权威模型的 summary只保留统计，hits另含全部接收交点；display还提供至多360条实际路径，full返回所有路径及其事件。`path_count`是全部路径数，不能把显示抽样数当作物理样本数。像元和功率预算始终使用实际全样本。几何由独立geometry操作提供。

### 界面相位与接收复振幅

提供 `jones_uv` 后，`trace` 按声明的入射偏振追迹复振幅。用 `--options-file` 传给 CLI，或在 API 的 `options` 中传递同一对象。

```json
{"detail": "hits", "jones_uv": [[1, 0], [0, 0]]}
```

每对数分别为源局部横向 u、v 分量的实部和虚部。示例为 u 线偏振。向量会归一化到发射样本的功率。工作台在两种模式的「接收面复振幅」分析里提供同样的输入。

结果的接收样本带有 `opl_mm`、`field.re` 和 `field.im`。两个数组按全局 X、Y、Z 排列。`full` 也记录逐面复振幅，接收 CSV 包含光程和六个复振幅分量。界面作用及物理定义见[数据契约](docs/OPTICS_DATA_CONTRACT.md#界面相位与相干射线)。

权威模型支持 `"spatial_coherence":"coherent"`。与 `jones_uv` 一起传入后，求解器按视场和波长将每条路径的复场重建到同一平面探测器，各波长分别输出相机像元积分功率。`detector_id` 可指定要重建的相机。结果 `interference[]` 含 `detector_id`、`wavelength_nm`、`pixel_power[v][u]`、`valid_pixels[v][u]` 和 `field_summaries`。`export --kind interference` 或 `POST /api/v1/export` 可提取物理像元坐标和功率。[运行示例](docs/AGENT_QUICKSTART.md#在相机上计算横向剪切的干涉条纹)

直接提交旧场景时保留旧输出格式：display上限260条，full的事件/线段采用索引表。兼容格式与权威模型格式由schema区分，不能混用字段。

每次结果的 execution 保存完整原请求、补齐默认值的 options、request_sha256、后端版本/源码摘要、NumPy/SciPy 版本和耗时。`completed` 是执行状态；补偿是否达到梯度判据另见 convergence。OPL 有值不自动表示已定义相干振幅或偏振。

## CLI Agent 快捷入口与参数修改

```powershell
python -m ope_optics guide --format markdown
python -m ope_optics capabilities --summary
python -m ope_optics examples folded_mirror --format model --out output/folded.model.json
python -m ope_optics trace examples/singlet.json --set /source/lambda_nm=633 --detail hits --out output/633.json
python -m ope_optics patch output/folded.model.json --set /elements/@M1/parameters/geometry/radius_mm=-200 --out output/edited.json
python -m ope_optics postprocess output/633.json --format markdown
```

`guide` 输出契约/单位/转换/结果字段导航；`capabilities --summary` 输出紧凑摘要；`examples <id> --format model` 直接生成 `ope-optical-model-v1`。JSON Pointer 支持 add/replace/remove、`~0`/`~1` 转义、数组追加 `-`，以及 `/elements/@<id>/...`（或 `/surfaces/@<id>/...`、`/components/@<id>/...`）按 `id` 定位元素。`postprocess` 从 `trace` / `performance` / `geometry` 等结果提取预算闭环、R50/R80/R95、分视场分波长主光线、相干干涉条纹可见度与 route 序列，输出 JSON/Markdown/CSV。主光线记录的 `reference_method` 标明实际瞳中心采样或质心近邻估计。探测器按波长统计有命中的像元，包含完全相消的暗像元。独立源样本按强度叠加。`export` 另支持 `--kind by_group` 与 `--kind routes`。

## Zemax 处方互转

`exchange from-ope` 接受当前 `ope-optical-model-v1`、工作台 `ope-optical-project-v1` 的活动模型及已有顺序处方。支持共轴及 3D Coordinate Break 折返、MIRROR 反射、IgnoreSurface 跳过、`--config` 多组态、平表面偏心孔径、`virtual_propagation` 有符号虚传播、Afocal/ExitPupil OPD 对照。`exchange to-ope --all-wavelengths --format model` 将所有波长、材料折射率和分视场的入瞳中心写进同一个可编辑模型。`--format project` 为每个波长生成一份单色模型。

```powershell
.\optics.cmd exchange from-ope python_backend/examples/agent_singlet.json --out output/lens.exchange.json
.\optics.cmd exchange export-zemax output/lens.exchange.json --out output/lens.zmx
.\optics.cmd exchange import-zemax output/lens.zmx --config 1 --out output/readback.exchange.json
.\optics.cmd exchange to-ope output/readback.exchange.json --format model --all-wavelengths --cone-half-angle-rad 0.04 --out output/imported.model.json
.\optics.cmd exchange to-ope output/readback.exchange.json --format project --all-wavelengths --cone-half-angle-rad 0.04 --out output/imported.project.json
.\optics.cmd exchange compare output/lens.zmx --config 1 --wave 1 --out output/compare.json
```

`to-ope --format model|project` 输出当前格式；默认 `legacy` 保持旧脚本行为。有限物点需明确圆锥，无穷远物需 `--launch-z-mm` 与 `--beam-diameter-mm`；多波长需选择 `--wavelength-nm`。`from-ope --stop-id` 可明确覆盖 STOP。结果已有时需 `--force`。原生工具使用本机 ZOS-API，离线 JSON 转换不依赖 Zemax。完整坐标/材料/采样说明及 `compare/recheck` 见[实现原理](docs/PRINCIPLES.md)。

## Python 与 Node 接口

```python
from ope_optics.api import execute, examples
scene = examples('singlet')
result = execute('trace', scene, {'detail': 'hits'})
```

```javascript
const optics = require('./python-client.cjs');
const fs = require('node:fs');
const scene = JSON.parse(fs.readFileSync('examples/singlet.json', 'utf8'));
const result = await optics.trace(scene, {detail: 'hits'});
```

Node 适配器是异步的；第三个参数可传 `signal`、`timeoutMs`、`onProgress`。没有第二个 JS 生产求解器。`require('./optics-server.cjs').createOpticsServer()` 仍提供 `listen(port)` / `close()`，实际启动同一个 Python 服务。

## HTTP

```powershell
python -m ope_optics serve --app-root . --port 8765
```

仅监听 127.0.0.1。检查 Host/Origin，不开放跨域 CORS，不提供任意文件路径访问。完整路由见[openapi.json](openapi.json)。旧 `/api/v1/sequential/` 前缀是同一服务的别名。

| 方法 | 路径 | 含义 |
|---|---|---|
| GET | /api/v1/health | 后端指纹、操作和运行限额 |
| GET | /api/v1/capabilities | 器件/材料/默认参数 |
| GET | /api/v1/examples/nonsequential 或 /api/v1/examples/nonsequential/{id} | 八个空间示例列表/输入 |
| GET | /api/v1/examples | 顺序分析与验证示例列表 |
| GET | /api/v1/examples/refractive 或 singlet | 共享多视场折射与有限共轭单透镜成像示例；八个空间示例位于 examples/ |
| POST | /api/v1/geometry 或 validate | `{document, options:{}}`，返回几何预览或校验 |
| POST | /api/v1/littrow | `{document, component_id}`，对场景、权威模型或工程中的反射光栅计算三维 Littrow 姿态（含前置元件偏折后的实际主入射方向与介质折射率） |
| POST | /api/v1/jobs | `{operation, document, options, revision}`，202 接受任务 |
| GET | /api/v1/jobs/{id} | 状态、进度；完成后带 result |
| DELETE | /api/v1/jobs/{id} | 取消指定任务 |
| GET | /api/v1/jobs | 任务元数据列表 |
| DELETE | /api/v1/jobs | 取消该服务的全部任务 |

状态为 queued/running/completed/failed/cancelled。仅 completed 含结果；失败/取消不会保留伪完成结果。前端还核对结果摘要与其请求是否相同。

默认串行计算、最多 3 个排队任务、保留最多 12 项；单请求最多 32 MiB，单结果 64 MiB，单任务 300 秒。服务采用常驻预热计算子进程消除每次请求的解释器与科学计算库冷启动开销；取消、超时或输出超限时立即终止当前子进程并自动重建干净工作进程，隔离状态无残留。超时可通过启动参数 --timeout-ms 调整。内存结果在重启后清空，请及时导出。大场、相位图或 full 路径超过限额会明确失败，选择 display/hits/summary 或减少单次规模。

## 复场与 CSV

ASM/BLAS/Fresnel/Fraunhofer、相位/振幅面都由 Python NumPy FFT 执行。输入网格最大 512×512、最多 12 阶段；相干瞳入口最大 256×256，保留原 0.1 rad 等边界，见[模型约定](RAY_WAVE_HANDOFF.md)。零距离传播保持输入场；频谱过滤是非零传播的显式算法行为。

CSV 导出只处理固定结果记录，不重跑计算。文本字段以 =、+、-、@ 开头时加单引号，负数等数值保持原样。网页 CSV 用显示所需列，Python export 还提供完整 rays/hits/detectors/scan/field 列；两者不包含独立光学计算。

## 波前补偿与复算（R2.11）

```powershell
.\optics.cmd compensate python_backend/examples/sequential_singlet.json --method bidirectional --field-index 1 --grid 11 --zernike-terms 16 --pupil-scope illuminated --out result.json
```

- 默认使用主波长、16 项 Fringe、9×9 网格、0.95 瞳半径和实际照明。显式 STOP 优先，省略时由公共限制孔径分析确定。检查 `stop_id`、`stop_selection` 和 `actuator.origin_mm`。
- `pupil_scope=illuminated` 取实际照明与几何通光的交集。`full` 对整个采样瞳设计，仍保留光学元件截光。两者均按有效瞳样本等权，各场另有视场权重。每场 `sampling` 给出总数、几何通过数、照明通过数、采用数、权重和网格下标。
- `--actuator phase` 自动选用现有相位面或插入相位面。可用 `--surface-id` 指定要重新拟合的已有相位面。`--actuator zernike_sag` 需要指定折射面或反射面。`--zernike-indexing` 可选 fringe、noll、osa。
- `bidirectional` 将原始视场列表中从零开始的 `field_index` 作为单场目标，其他视场用于复查。联合补偿可用 `direct-newton`。旧八项固定出瞳实验可通过 Python 或 CLI 选项 `{"basis":"legacy8"}` 重放。
- `fields[].after_rms_nm` 采用本次主光线落点和去活塞波前。`bidirectional_metrics.after_rms_nm` 采用原固定目标和指定参考球。补偿移动主光线时两者可以不同。
- `after_image_plane_spot_rms_um` 以固定目标为中心统计接收面局部横向落点。短名 `after_spot_rms_um` 从 R2.11 起指向这个量。读取旧版最短距离统计时使用 `after_closest_approach_rms_um`。补偿前同理。
- 取结果的 `compensated_model` 单独保存，或用 MCP 的 `out_model_path`。对该模型执行 `performance` 自动沿用保存的光阑及性能选项，显式参数可覆盖。用 `replay_performance_options` 查看设置。补偿迭代固定入射样本，性能复算重新瞄准。若改变光阑前的面形或瞳映射，请对照有效掩模、参考点和波长。
