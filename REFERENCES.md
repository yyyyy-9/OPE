# 参考资料

公式与运行所需系数列于本文件和MODEL.md；在线地址仅供出处核对，离线运行不依赖网页。

## 光学公式与实现参考

- US6317448B1，*Bandwidth estimating technique for narrow band laser*，2001-11-13；参见Fig.10、Coarse Wavelength Measurement、Fine Wavelength Measurement、Etalon Assembly。<https://patents.google.com/patent/US6317448B1/en>。参数对应见PATENT_EXAMPLE.md。
- MKS/Newport，*The Grating Equation*：<https://www.newport.com/n/the-grating-equation>。具体级次符号以MODEL.md的局部向量约定为准。
- Ismail等，*Fabry–Pérot resonator: spectral line shapes, generic and related Airy distributions, linewidths, finesses, and performance at low or frequency-dependent reflectivity*，Optics Express 24 (2016), 16366–16389；PMID27464090。Airy公式与finesse的区别参考。
- *Physically Based Rendering*, 3rd ed., *Realistic Cameras*：<https://pbr-book.org/3ed-2018/Camera_Models/Realistic_Cameras>。有限表面、光阑与实光线组织参考。
- KrakenOS：<https://github.com/Garchupiter/Kraken-Optical-Simulator>。器件坐标与状态组织参考。

光学计算代码为独立实现；没有引入上述开源求解器的代码或运行依赖。实现参考不等于独立求解器对照验证。

## 标量衍射

- Diffractsim：[作者仓库](https://github.com/rafael-fuente/diffractsim)与[角谱方法](https://github.com/rafael-fuente/diffractsim/blob/main/diffractsim/propagation_methods/angular_spectrum_method.py)。参考FFT角谱的输入、传播核与倏逝分量约定。
- Diffractio：[作者算法说明](https://diffractio.readthedocs.io/en/latest/source/tutorial_scalar/algorithms/tutorial.html)。参考标量传播方法的适用范围；本版没有实现该库的全部算法。
- waveprop：[作者仓库](https://github.com/ebezzam/waveprop)与[Rayleigh–Sommerfeld/角谱实现说明](https://github.com/ebezzam/waveprop/blob/master/waveprop/rs.py)。参考ASM、带限、Fresnel、Fraunhofer、零填充及采样约定。

本版FFT、传播、非球面求交均自行实现，没有复制或打包这些库的光学内核。支持范围与采样要求见[WAVE_OPTICS.md](WAVE_OPTICS.md)；任意倾斜面三维矢量角谱重排（ASR）、半解析焦散穿越与高 NA Debye 矢量衍射的扩展实现见 [docs/PRINCIPLES.md](docs/PRINCIPLES.md)。

- Hu 等，*Diffraction modeling between arbitrary planes using angular spectrum rearrangement*，Optica 12(1), 39–45 (2025)，DOI 10.1364/OPTICA.544604：任意倾斜平面间三维矢量/标量角谱重排（ASR）方法参考。

## Sellmeier材料系数

采用n²=1+ΣB_j λ²/(λ²−C_j)，λ以μm计，C单位μm²。只提供实折射率，无吸收或温度变化。

|材料|B₁,B₂,B₃|C₁,C₂,C₃|允许波段|
|---|---|---|---|
|熔石英|0.6961663, 0.4079426, 0.8974794|0.0684043², 0.1162414², 9.896161²|210–3710 nm|
|CaF₂|0.5675888, 0.4710914, 3.8484723|0.050263605², 0.1003909², 34.649040²|230–9700 nm|
|N-BK7|1.03961212, 0.231792344, 1.01046945|0.00600069867, 0.0200179144, 103.560653|300–2500 nm，保守范围|

熔石英：I.H.Malitson，*Interspecimen Comparison of the Refractive Index of Fused Silica*，JOSA55,1205–1209(1965)，20°C，DOI10.1364/JOSA.55.001205。<https://opg.optica.org/josa/abstract.cfm?uri=josa-55-10-1205>。

CaF₂：I.H.Malitson，*A Redetermination of Some Optical Properties of Calcium Fluoride*，Applied Optics2,1103–1107(1963)，24°C，DOI10.1364/AO.2.001103。<https://opg.optica.org/ao/abstract.cfm?uri=ao-2-11-1103>。不能据此外推193.35 nm。

N-BK7：厂商公开数据表，<https://media.schott.com/api/public/content/41e799d0bf874807a0bb8e702fbb75b5?v=54856406>。不得将可见光示例镜片外推248 nm。

## 示例假设

独立FP示例使用常数n=1.5014785577840384、R₁=229.87777088820317 mm、R₂=∞、厚3 mm表达193.35 nm下EFL458.4 mm的名义镜片；该常数处方不替代限定波段材料库。需要所用波长下的实际透镜处方时，应输入有依据的数据。

## 显示依赖

Three.js r161：<https://github.com/mrdoob/three.js/tree/r161>。本地文件保留MIT许可、来源与哈希；用途为显示和选取。详见THIRD_PARTY_NOTICES.md。


## 光线与复场连接

Ho等，*A Differentiable Wave Optics Model for End-to-End Computational Imaging System Optimization*，2024预印本/ICCV2025，[3.1节](https://arxiv.org/html/2412.09774v1)：由光程构造瞳面相位，再进入波动传播。Shi等，J. Synchrotron Radiat.21,669–678(2014)，[DOI10.1107/S160057751400650X](https://journals.iucr.org/s/issues/2014/04/00/hf5257/)：统计混合方法具有不同的相干范围。

本版自主实现受控单向瞳面连接，没有复制上述求解器或声称实现通用双向变换。公式、实施边界和原文对应关系见[RAY_WAVE_HANDOFF.md](RAY_WAVE_HANDOFF.md)。
