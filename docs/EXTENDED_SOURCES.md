# 光源宽度约定与相关参考资料

当前参数与使用方法见[扩展光源说明](EXTENDED_SOURCE_GUIDE.md)。

## 发散角的定义

“1 mrad”需要同时给出分布和宽度约定。

| 一维角分布 | 标准差 / mrad | 含义 |
|---|---:|---|
| 均匀，全宽 1 mrad | 0.28868 | 在 ±0.5 mrad 内等角宽区间等功率，外部为零 |
| 高斯，FWHM 1 mrad | 0.42466 | ±0.5 mrad 为半高点，外部仍有能量 |
| 高斯，FWHM 0.67978 mrad | 0.28868 | 与第一行等均方根宽度，便于单独考察分布形状 |

对于同一入射复场叠加不同倾角、各角互不相干的情形，可重用逐角扫描得到的单角功率响应 \(H(\theta,\lambda)\)，按角功率密度积分。若扫描只覆盖 ±1 mrad，FWHM 为 1 mrad 的高斯约有 1.85% 功率落在范围外。应扩大范围或标明截断比例和归一化分母。若发散来自同一相干光束的波前曲率，应在复场中定义曲率，避免再把它当作独立角展宽重复加入。


## 相关参考资料

- [Optiland 源码](https://github.com/optiland/optiland) · [扩展源接口](https://www.optiland.org/docs/api/optic/optic.extended_source_optic.html) · [多源照明示例](https://www.optiland.org/docs/gallery/nonsequential/07_multi_source_illumination.html)
- [xrt 源码](https://github.com/kklmn/xrt) · [GeometricSource](https://xrt.readthedocs.io/raycing-sources.html) · [相干模传播](https://xrt.readthedocs.io/raycing-modes.html)
- [TM25RaySetTools](https://github.com/JuliusMuschaweck/TM25RaySetTools)
- [WOFRYimpl](https://github.com/oasys-kit/wofryimpl) · [IUCr 同行评议论文](https://journals.iucr.org/s/issues/2022/06/00/ay5600/)
- [OpticSim.jl 发射器文档](https://github.com/microsoft/OpticSim.jl/blob/main/docs/src/emitters.md) · [Mitsuba 发射器文档](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_emitters.html)
其他相关资料：[氙灯光源建模研究](https://ope.lightpublishing.cn/en/article/doi/10.3788/OPE.20192703.0552/)及[扩展源照明设计研究代码](https://github.com/Hao-Laboratory/TMM-FFlens)。这两项作为研究资料引用。直接复用代码时应按采用版本核对许可。
