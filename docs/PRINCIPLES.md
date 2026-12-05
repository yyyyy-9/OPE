# 核心实现原理与物理适用边界

本文档概述 Optical Path Explorer（OPE）底层光学内核 `ope_optics` 的数学形式、核心算法与物理适用范围。所有数值路径均采用 CPU `float64` / `complex128` 精度执行，由 GUI、CLI、HTTP 服务与 MCP 工具共享同一套算子实现。

---

## 1. 统一三维坐标框架与顺序 / SoA 非序列曲面求交

### 1.1 全局右手坐标系与唯一物理状态

OPE 使用单一模型结构 `ope-optical-model-v1`（及多方案容器 `ope-optical-project-v1`）表达光学系统：

- **单位约定**：空间位置、曲率半径、厚度、孔径全宽与几何光程（OPL）统一为 `mm`；真空波长与波前像差（OPD）为 `nm`；光谱宽度与扫描偏移为 `pm`；姿态角为 `deg`；光源发散全角为 `mrad`。
- **三维刚体姿态**：每个器件或独立界面在全局坐标系中由顶点位置 $\mathbf{p}_0 \in \mathbb{R}^3$ 与欧拉角 $(R_x, R_y, R_z)$ 定义主动正交旋转矩阵：
  $$\mathbf{R} = \mathbf{R}_z(R_z)\,\mathbf{R}_y(R_y)\,\mathbf{R}_x(R_x) = [\hat{\mathbf{u}},\ \hat{\mathbf{v}},\ \hat{\mathbf{n}}],$$
  局部坐标 $\mathbf{r}_{\text{loc}} = (u, v, z)^\mathsf{T}$ 与全局坐标满足 $\mathbf{r}_{\text{world}} = \mathbf{p}_0 + \mathbf{R}\,\mathbf{r}_{\text{loc}}$。
- **双模统一几何**：`mode="sequential"` 按显式面序或指定支路（`tracing.sequence` / `tracing.routes`）逐面推进；`mode="nonsequential"` 在同一套三维曲面、孔径与共享材料库（`media`）上按最近正传播交点与分支队列追迹，切换模式不会重写或近似几何。

### 1.2 解析与广义自由曲面求交

局部矢高函数 $z = S(u, v)$ 支持以下面形族及组合叠加，且同时兼容 NumPy 批量计算与 PyTorch `float64` 自动微分：

1. **球面、圆锥曲面与最高 `r16` 偶次非球面（`conic` / `sphere`）**：
   $$z(q) = \frac{c\,q}{1 + \sqrt{1 - (1 + K)c^2 q}} + \sum_{j=2}^{8} A_{2j}\,q^j, \qquad q = u^2 + v^2,\quad c = 1/R.$$
   纯圆锥面直接求解射线代入后的隐式二次方程并筛选前侧矢高支面；含偶次高阶项时，以解析圆锥根或有界区间导数分根隔离实根后执行带保护步长的 Newton 迭代至机器精度，单位法向由解析梯度 $(-\partial_u S, -\partial_v S, 1)$ 归一化给出，不以显示网格近似。
2. **正交柱面（`cylinder_u` / `cylinder_v`）**：分别取 $q = u^2$ 或 $q = v^2$，支持柱面圆锥与偶次多项式项。
3. **笛卡尔递推高阶 Zernike 自由曲面（`zernike`）**：支持 `fringe`、`noll`、`osa` 三种标准编号。角向谐波通过无极坐标奇点的 Cauchy-Riemann 笛卡尔递推 $C_m + i S_m = (\bar{u} + i\bar{v})^m$ 求值，径向多项式对 $\bar{q} = \bar{u}^2 + \bar{v}^2$ 作 Horner 嵌套求值与精确一阶导数计算，彻底消除顶点 $(0,0)$ 处的 $0/0$ 奇异性。
4. **双三次 Hermite $C^1$ 网格矢高（`grid_sag`）**：对实测干涉面形或热变形网格在矩形支撑域内执行连续一阶导数的双三次 Hermite 样条插值与局部 Newton 求交。
5. **楔角实体、曲面与相干 Fermat 光栅**：实体平板/透镜支持后表面绕局部 $u/v$ 轴的微小楔角（`wedge_x_deg` / `wedge_y_deg`）；光栅支持平面与二次曲面基底上的局部切向波矢匹配 $\mathbf{k}_{t,\text{out}} n_{\text{out}} = \mathbf{k}_{t,\text{in}} n_{\text{in}} + m\lambda_0 G\,\hat{\mathbf{u}}_g(u,v)$，启用 `coherent_grating=true` 时严格叠加周期刻槽空间相位 $\Phi_g(\mathbf{r}) = 2\pi m G (\mathbf{r} - \mathbf{r}_0)\cdot\hat{\mathbf{u}}_g$ 以满足斜入射衍射波前的等光程（Fermat）条件。

### 1.3 单轴双折射晶体与梯度折射率（GRIN）介质

- **单轴各向异性晶体（`model="birefringent"`）**：给定寻常光/非寻常光折射率 $(n_o, n_e)$ 与任意三维光轴单位向量 $\hat{\mathbf{c}}$，在界面处严格守恒切向相波矢 $\mathbf{q}_\parallel$：
  - 寻常模（o 光）满足球面色散关系 $|\mathbf{q}_o|^2 = n_o^2$，能流方向与相波矢同向；
  - 非寻常模（e 光）直接求解各向异性色散曲面二次方程 $\mathbf{q}_e^\mathsf{T}\boldsymbol{\varepsilon}^{-1}\mathbf{q}_e = 1$ 得到精确法向分量，再按电磁能流方向计算坡印廷（Poynting）光线单位向量 $\hat{\mathbf{s}}_e = (\boldsymbol{\varepsilon}\mathbf{q}_e)/|\boldsymbol{\varepsilon}\mathbf{q}_e|$（自然给出晶体内部空间走离 Walk-off），并以精确射线光程率 $n_{\text{ray}} = \mathbf{q}_e \cdot \hat{\mathbf{s}}_e$ 累积相位光程。非序列模式下支持入射偏振向 $\hat{\mathbf{e}}_o, \hat{\mathbf{e}}_e$ 本征态自动投影与双路分支追迹。
- **梯度折射率与热透镜介质（`model="grin"`）**：采用 Sharma 正则哈密顿光学微分方程：
  $$\frac{\mathrm{d}\mathbf{r}}{\mathrm{d}\tau} = \mathbf{p}, \qquad \frac{\mathrm{d}\mathbf{p}}{\mathrm{d}\tau} = n(\mathbf{r})\nabla n(\mathbf{r}), \qquad \frac{\mathrm{d}(\mathrm{OPL})}{\mathrm{d}\tau} = n^2(\mathbf{r}),$$
  使用矢量化四阶 Runge-Kutta（RK4）积分穿过非均匀体介质，并在出射曲面上执行精确边界 Newton 着陆。

### 1.4 矢量化 Struct-of-Arrays（SoA）非序列波前队列

`ns_batch` 将活动光线组织为紧凑的二维/一维连续 NumPy 数组队列（起点、方向、权重、波长、介质状态、路径签名与可选三维复电场）：每步弹跳先做 $(N_{\text{active}}, M_{\text{objects}})$ 包围球快速剔除，再按器件类型批量求交、选取最近正向实交点（忽略 $\le 10^{-7}\,\text{mm}$ 自交），并用 `np.bincount` 直接完成百万级光线在面阵探测器上的像元统计与能量闭合核算。

---

## 2. 相干复振幅传播、多层薄膜与干涉后处理

### 2.1 三维横电场输运与多层膜特征矩阵

启用 `jones_uv` 时，每条发射样本在其释放点建立正交横向基 $(\hat{\mathbf{u}}_0, \hat{\mathbf{v}}_0)$ 并携带全局三维复电场 $\mathbf{E} \in \mathbb{C}^3$（时间因子约定 $\exp(-i\omega t)$，自由传播累积 $\exp(+i 2\pi n\,\Delta s / \lambda_0)$）：

- **裸介质界面**：分解入射局部 $s / p$ 偏振分量，计算带符号的精确 Fresnel 复反射/透射系数（透射振幅含法向能流因子 $\sqrt{(n_t\cos\theta_t)/(n_i\cos\theta_i)}$ 以保证 $|\mathbf{E}|^2$ 直接对应光线携带功率；全反射区间 $Q < 0$ 保留精确模 1 复相移）。
- **2×2 Abeles 特征传输矩阵多层膜（`coating.type="multilayer"`）**：对任意层数、含消光系数 $\tilde{n}_j = n_j + i k_j$ 与物理厚度 $d_j$ 的各向同性介质/吸收膜堆，计算每层相位厚度 $\delta_j = \frac{2\pi}{\lambda_0}\tilde{n}_j d_j \cos\theta_j$ 与 $s/p$ 光学导纳 $\eta_j$，连乘 2×2 特征矩阵：
  $$\mathbf{M} = \prod_{j=1}^{L} \begin{bmatrix} \cos\delta_j & -\frac{i}{\eta_j}\sin\delta_j \\ -i\eta_j\sin\delta_j & \cos\delta_j \end{bmatrix},$$
  自动识别光线是从外侧环境还是基底侧入射并按实际物理层序或逆序求得 $(r_s, r_p, t_s, t_p)$ 及膜层吸收率 $A = 1 - R - T$。
- **外部散射矩阵表（`smm_coating`）**：支持按入射角插值导入外部严格电磁求解器生成的复反射/透射幅相表 $(r_s, r_p, t_s, t_p)$。

### 2.2 光管雅可比重建与 3×3 Gauss-Legendre 亚像元积分

在空间相干相机模式（`spatial_coherence="coherent"`）下，同一视场与波长的采样网格在入瞳相邻样本间构成三角光管网格：

- 在探测器平面上，各支路（route）按投影面积雅可比比值 $\sqrt{\mathrm{d}A_{\text{src}} / \mathrm{d}A_{\text{det}}}$ 缩放振幅，并以重心线性插值光程相位与缓变包络（彻底避免高载频包裹相位直接插值造成的伪消光）。
- 每个探测器物理像元 $[u_i \pm \Delta u/2] \times [v_j \pm \Delta v/2]$ 内采用二维 **3×3 Gauss-Legendre 求积节点**（共 9 个亚像元高斯点）先对所有到达支路的三维复电场作相干矢量和，再按高斯权重积分像元功率：
  $$P_{j,i} = \Delta u\,\Delta v \sum_{q=1}^{9} w_q \left|\sum_{r \in \text{routes}} \mathbf{E}_r(u_i + \xi_q, v_j + \eta_q)\right|^2,$$
  从而精确复现高密条纹下的有限像元孔径调制度衰减 $\operatorname{sinc}(\Delta u / \Lambda)$。

### 2.3 多反射路径截断无源性审计与 `.npz` 零重追迹后处理

- **路径截断审计（`truncation_audit`）**：在谐振腔或多表面楔板干涉中，低 `max_events` 截断高阶往返路径时，即使被截断的非相干功率 $P_{\text{trunc}}$ 很小，其相干交叉项振幅上界仍可达 $2\sqrt{P_{\text{coh}} P_{\text{trunc}}}$。求解器每次相干追迹均自动校验无源能量守恒（$P_{\text{coh}} + P_{\text{escaped/absorbed}} \le P_{\text{launched}}$）与 Cauchy-Schwarz 振幅误差界；`convergence` 命令可自动扫描多组 `max_events` 验证总功率、条纹可见度、二维强度 $L_2$ 差与亮区相位收敛。
- **解耦复场归档（`.npz`）与 FTPSI**：导出的 `ope-interference-archive-v1` 档案按支路保存像元复电场及 3×3 高斯节点复场（`exact_gauss_3x3`，超大面阵自动采用内部局部波矢梯度 + 边缘精确 9 节点混合模式 `gradient_gauss_3x3_edge_exact`），使离线 `remix_routes()` 调整镀膜反射率或筛选子支路时与实时积分保持 $< 10^{-12}$（全节点模式）的一致性；同时支持多波长波数扫频傅里叶变换相移干涉（FTPSI）光程谱峰值解调。

---

## 3. 固定出瞳波前、可微逆优化与任意平面 / 高 NA 矢量衍射

### 3.1 固定出瞳 / 规范光阑波前与像质传递函数

- **双瞳采样测度**：顺序像质 `performance` 支持在近轴出瞳参考圆域均匀采样（`pupil_sampling="exit_plane"`）或在真实无光焦度平面光阑上均匀采样并续追至像面（`pupil_sampling="normalized_stop"`）。斜入射准直光束在固定释放面上显式赋予入射平面波初始程函 $S_{\text{in}}(\mathbf{P}) = n_{\text{in}}\,\mathbf{k}\cdot(\mathbf{P}-\mathbf{P}_0)$。
- **精确参考球交点 OPD**：以实际主光线像面交点 $\mathbf{C}$ 为参考球心、主光线出瞳交点距离 $R_{\text{ref}} = |\mathbf{P}_c - \mathbf{C}|$ 为半径（无焦系统自动切换垂直主光线的平面参考波前），求解每条光线与参考球的精确交点距离 $t_j$，定义 $\mathrm{OPD}_j = 10^6\,[L(\mathbf{P}_j) + n_{\text{img}} t_j - (L(\mathbf{P}_c) + n_{\text{img}} t_c)]$（单位 `nm`）。
- **几何与标量衍射 OTF**：几何 OTF 直接由像面离散落点的二维特征函数计算；标量衍射 OTF 在像方 $\mathrm{NA} \le 0.3$ 且相邻瞳采样相位步进满足 Nyquist 条件时，利用参考球距离函数的二阶 Hessian 构造局部像面仿射基底 `image_basis`，由复瞳函数自相关 FFT 求得。

### 3.2 多视场 PyTorch `float64` 可微波前补偿

`compensate` 支持在固定拓扑与有效孔径掩模下最小化多视场加权波前方差 $J(\boldsymbol{\theta}) = \sum_f w_f\,\overline{\mathrm{OPD}_f(\boldsymbol{\theta})^2} + \gamma\|\boldsymbol{\theta}\|^2$：

- **两类物理执行器**：内部均匀间隙薄相位板（`actuator="phase"`，按局部相位梯度 $\nabla_\perp W$ 严格偏折下游光线并累加光程）与自由曲面反射镜/透镜面（`actuator="zernike_sag"`，直接优化表面 Zernike 矢高系数并写回补偿后模型）。
- **隐函数一阶导数**：曲面求交根 $F(t,\boldsymbol{\theta})=0$ 与固定瞳瞄准根 $\mathbf{G}(\mathbf{s},\boldsymbol{\theta})=\mathbf{0}$ 均在无梯度上下文中快速收敛至高精度数值根，再经隐函数定理 $\mathrm{d}t/\mathrm{d}\boldsymbol{\theta} = -F_t^{-1}F_{\boldsymbol{\theta}}$ 与 $\mathrm{d}\mathbf{s}/\mathrm{d}\boldsymbol{\theta} = -(\partial\mathbf{G}/\partial\mathbf{s})^{-1}(\partial\mathbf{G}/\partial\boldsymbol{\theta})$ 注入 PyTorch `float64` 计算图，交由带强 Wolfe 线搜索的 L-BFGS（或 SciPy L-BFGS-B）求解。执行完成状态（`completed`）与梯度范数收敛判据（`converged`）严格分开报告。

### 3.3 统一场追迹、半解析焦散穿越、三维矢量 ASR 与高 NA Richards-Wolf 衍射

当光束穿越内部中继焦点焦散区、硬边孔径菲涅耳衍射区或入射至大倾角探测器（最高 $90^\circ$ 正交面）时，`field_tracing` 与 `asr_diffraction` 提供四级精确波动算子：

1. **拓扑 Maslov / Gouy 相移追踪**：沿光管三角网格逐段监测横向映射矩阵 $\mathbf{P}_1 \mathbf{P}_0^{-1}$ 的实特征值负号个数（焦线穿越重数 $0, 1, 2$），自动累积 $-\frac{\pi}{2}\mu$ 拓扑 Maslov 相移。
2. **半解析二次导引相位剥离（`sa_asm` / `propagate_semi_analytical`）**：由中心向外解包裹局部相位差分，加权最小二乘拟合主导倾角 $(t_x, t_y)$ 与二次波前曲率 $(c_x, c_y)$ 并从输入复场剥离。在焦点邻域 $|1 + z c| \to 0$ 处采用残余啁啾抵消的精确 Huygens-Collins 矩阵三乘积分；在焦散前后非奇异区采用 Talanov 坐标缩放角谱传播并自动赋予倒置轴的 $(-i)$ Gouy 相移因子。
3. **任意平面三维矢量角谱重排（ASR，`propagate_vector_asr`）**：基于三维平面波角谱旋转投影关系 $(f_u, f_v)^\mathsf{T} = \mathbf{Q}_\perp^\mathsf{T}\mathbf{f}_{\text{world}}$（突破平行平面 FFT 限制，支持任意三维平移与 $0^\circ\text{–}90^\circ$ 旋转靶面），满足横波条件 $k_x E_x + k_y E_y + k_z E_z = 0$ 与磁场 $\mathbf{B} = \mathbf{s}\times\mathbf{E}$，通过振幅加权非均匀频率分箱与最优结合序矩阵三乘（Matrix Triple Product）合成靶面完整六分量电磁场 $(\mathbf{E}, \mathbf{H})$ 及法向坡印廷通量密度 $|\operatorname{Re}(\mathbf{E}\times\mathbf{H}^*)\cdot\hat{\mathbf{n}}|$。
4. **高 NA 矢量 Debye / Richards-Wolf 衍射（`debye_vector_asr`）**：针对大数值孔径聚焦物镜，支持正弦阿贝（$\sqrt{\cos\theta}$）或均匀切趾、三维偏振旋转输运矩阵（产生真实高 NA 纵向分量 $E_z$）以及倾斜离焦靶面上的 ASR 矢量合成，同时保证离散 Parseval 法向积分通量与入瞳输入功率守恒。

---

## 4. Zemax `.zmx` / `.AGF` 双向互转、默认膜库校验与内嵌溯源

### 4.1 免许可纯 Python 引擎与原生 ZOS-API 桥接

`exchange` 模块围绕显式中间处方格式 `ope-lens-exchange-v1` 提供双引擎架构：

- **`--engine text`（纯 Python 免许可模式）**：直接解析与写出标准 UTF-16LE / ANSI `.zmx` 文件及 `.AGF` 玻璃目录公式（内置常用熔石英、`N-BK7`、`CaF2`、`H-K9L`、`C79-80` 等 Sellmeier 系数回退），确定性展开 `COORDBRK`、内联表面偏心倾斜 `SCBD`、坐标返回（Coordinate Return）、参数拾取（`PPAR`/`PZUP`/`GLAS`/`CURV`/`CONI`）以及多组态编辑器（`MCE`）操作数。
- **`--engine native`（本机 OpticStudio ZOS-API 模式）**：在 Windows 上按需编译随包附带的轻量 C# 桥接器 `zemax_bridge.cs`，启动隔离的后台 ZOS-API 实例完成构建、重开读回核对（`check_build`）以及同发射状态下的逐面光线坐标/方向/OPD 对照（`compare`）。
- **几何自愈与审计**：`zmx-to-ope` 对 `.zmx` 中 `DIAM = 0`（自动口径）的表面按全视场多波长实际光线包络自动求解物理通光口径，并在导出模型时内置执行三维几何与面序健康审计（`geometry_sanity`），拦截未声明 `virtual_propagation=true` 的异常反向步进（$t < 0$）或口径截断。多组态系统可通过 `split-configs` 拆解为剥离全部忽略面（`HIDE`/`IGNR`）的独立单组态 `.zmx`，或通过 `zmx-to-nonseq` 物理合并为单一非序列干涉腔模型。

### 4.2 默认 `COATING.DAT` 校验与压缩备注内嵌溯源

为防止自定义多层膜、吸收膜或未注册膜名在跨软件交接时发生静默物理失真：

- **默认膜库白名单**：仅 OpticStudio 默认 `COATING.DAT` 中具有确定物理定义的膜层（单层 $\lambda/4\ \mathrm{MgF_2}$ 增透膜 `AR`，以及理想透射膜 `I.0`、`I.05`、`I.50`、`I.95`、`I.98`、`I.99`、`I.995`、`I.99999999`）在双向转换中标记为无损 `preserved` 并在导入时自动激活；外部 `.zmx` 中的未知厂商膜名默认保持未激活且标记为 `unresolved`（可通过 `--no-zmx-coatings` 全面禁用自动激活）。
- **严格门禁（`--strict`）**：当 OPE 面包含膜层吸收、自定义反射/透射附加相移、任意多层 TMM/SMM 膜堆、标签与物理参数冲突或不在默认 `COATING.DAT` 中的膜名时，`ope-to-zmx --strict` 与 `export-zemax --strict` 拒绝静默投影并返回逐面 `COATING_TRANSFER_LOSS` 明细。
- **零旁文件压缩溯源（`OPE_COATING_PROVENANCE_V1`）**：非严格导出有损处方时，转换器将受损表面的完整原始镀膜元数据经 UTF-8 JSON + `zlib` 压缩 + URL-safe Base64（`b64z:` 前缀）分块写入 `.zmx` 标准系统备注行（`NOTE 0`），并在原生读回时直接结合磁盘原始 `NOTE 0` 记录绕过软件备注缓冲区长度限制。任何分块缺失或篡改均会在重导与 `inspect` 时触发显式截断/损坏告警，绝不误报为无损。

---

## 5. 物理适用范围与建模边界汇总

| 物理模块 | 适用条件与已验证范围 | 明确拒绝或需切换算子的边界 |
| --- | --- | --- |
| **几何与非序列追迹** | 分离均匀实体、单轴双折射晶体、连续 GRIN 体介质、最高 `r16` 偶次非球面、Zernike 与 `grid_sag` 自由曲面 | 不支持未知边界拓扑的任意嵌套体介质、体散射蒙特卡洛荧光或表面粗糙度双向散射分布函数（BSDF） |
| **光栅与微结构** | Fermat 局部相位匹配方向关系、声明级次效率与 TE/TM 相位 | 不内置严格耦合波分析（RCWA）或边界元（BEM）槽形电磁效率求解；真实衍射效率需由外部求解后通过参数或 `smm_coating` 导入 |
| **FP 与扩散片** | 逐光线解析 Airy 多光束强度透射率、确定性高斯/锥角抽样 | 仅输出功率权重，不生成相干复电场；含启用态 FP 或扩散片的支路不可执行相干振幅叠加 |
| **相干光管 vs 统一场追迹** | `coherent` 适用于无焦散、法线倾角 $\le 0.1\,\text{rad}$ 的准直光管干涉；`field_trace` 适用于中继焦点、硬边衍射与 $0^\circ\text{–}90^\circ$ 倾斜面 | 部分空间相干扩展光源的互强度（Mutual Intensity / Wigner）传播尚未内置，多视场样本按非相干强度相加 |
| **顺序像质与可微优化** | 精确参考球 OPD、几何 OTF、像方 $\mathrm{NA} \le 0.3$ 标量瞳 FFT 衍射 MTF、固定有效孔径掩模下的 L-BFGS 一阶自动微分 | 标量像质 FFT 拒绝 $\mathrm{NA} > 0.3$ 或瞳面欠采样波前（高 NA 紧聚焦请改用 `debye_vector_asr`）；不提供跨硬孔径遮挡跳变的二阶导数 |

在实际工程判读中，任何数值输出均应结合 `inspect`、`audit` 与 `convergence` 返回的能量闭合差、采样网格密度及路径截断残差进行收敛核查。

## 6. 统一瞳面与波前补偿状态

性能分析与补偿共用 `pupil_state.py` 的光阑解析、三维瞄准和入射状态；显式 STOP 优先。实际照明按源尺寸与发散范围筛选，设计全瞳仍保留真实器件截光。写回模型保留用于复算的采样、瞳半径与照明设置。

`direct-fermat` 采用费马光程的一步近似；`direct-newton` 通过非线性重追迹联合修正；`bidirectional` 从一个视场的物点及目标像点进行正反追迹，在补偿面上求相位差。自动微分求解器作为可选方法保留。历史固定出瞳八项基函数可通过 `basis=legacy8` 显式调用。

固定目标参考球与逐场主光线参考球分别报告。像面点列 RMS 使用实际接收面交点到目标点的横向距离，直线最短距离 RMS 使用光线所在直线到目标点的距离。冻结倾斜项后按最终施加的系数重算；离散拟合残差、网格加密结果与多视场联合效果分别评价。

原生非序列导出提供 `exchange ope-to-zmx-nsc` 与 MCP `ope_convert_zmx`。`--spec-only` 可在普通 Python 环境生成对象规格；写入、回读与原生追迹使用本机 OpticStudio/ZOS-API。
