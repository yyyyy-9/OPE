# 第三方材料说明

项目自有代码、文档与合成示例采用 GNU General Public License v3.0 or later（见根目录 [LICENSE](LICENSE) 与 [COPYRIGHT](COPYRIGHT)）。第三方组件保留各自原始版权与许可证，分列如下。

## Three.js r161

`vendor/three-r161.js` 与 `vendor/controls-r161.js` 源于 Three.js r161，用于离线三维视图、相机轨道控制与表面拾取。许可证为 MIT，完整文本位于 [vendor/THREE-LICENSE.txt](vendor/THREE-LICENSE.txt)；源文件 URL 与 SHA-256 记录于 [vendor/sources.json](vendor/sources.json)。

## 公开专利图件与文献引用

`docs/us6317448b1_fig10.png` 复现公开专利 US6317448B1 的 Fig.10（Sheet 10 of 14），用于说明教学光路拓扑。原始图件与专利标识保留，来源、文件摘要及独立于项目许可的复现依据列在 [RIGHTS.json](RIGHTS.json)。公开参数与建模假设见 [PATENT_EXAMPLE.md](PATENT_EXAMPLE.md)。

USPTO 的 Patent information 对公开专利文本、图件的一般复现和版权声明例外作出说明。本图已核对专利原文与图页，按该说明记录引用依据。[原始专利](https://patents.google.com/patent/US6317448B1/en) · [USPTO 说明](https://www.uspto.gov/terms-use-uspto-websites#editorial-guidance)

光学公式、材料 Sellmeier 系数与衍射传播算法参考公开文献及开源文档（见 [REFERENCES.md](REFERENCES.md) 与 [docs/PRINCIPLES.md](docs/PRINCIPLES.md)）。本仓库光学求解器均为独立实现，未复制或打包外部光学求解器源码。

## Python 运行依赖

Python 后端（`ope-optics`）通过标准包管理器安装并使用 NumPy、SciPy、Matplotlib 与可选的 CPU PyTorch；本源码仓库不包含第三方二进制 wheel。NumPy 与 SciPy 采用 BSD 许可；Matplotlib 与 PyTorch 保留各自的许可声明，具体条款以其发行包内声明为准。

## 前端构建工具

预构建前端静态资源（`dist/`）由 TypeScript 5.9.3 与 Vite 8.3.5 生成；相关构建产物的第三方许可声明保留于 [vendor/VITE-LICENSE.md](vendor/VITE-LICENSE.md)。普通运行不依赖 Node、Vite 或 Playwright。
