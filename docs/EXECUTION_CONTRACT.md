# 计算请求、结果身份与收敛语义

## 当前契约

执行的机器可读定义为[execution.schema.json](../python_backend/src/ope_optics/execution.schema.json)，权威物理模型为[model_contract.json](../python_backend/src/ope_optics/model_contract.json)。前端与Python读取同一内容；没有分别维护迭代数、网格、方法和正则项的默认表。前端物理类型由契约生成，数值几何与材料约束仍由既有内核验证。

请求含`schema=ope-execution-v1`、`operation`、`document`和补齐默认值后的`options`。操作包括analyze、performance、compensate、trace、scan、wave、geometry和validate。未知选项、字符串代替数字、布尔代替整数和无效网格会被拒绝。

TypeScript的操作名称从契约派生；显示适配器仍有动态类型，Python是生产数值提供者。当前定义覆盖请求和输入结构；跨传播物理状态仍须按具体模型交接规则验证。

## 身份和记录

`execution.request_sha256`对完整请求摘要，包含操作、输入和所有有效选项；临时job ID、revision和耗时不进入该物理请求摘要。`input_sha256`继续用于原服务兼容，只代表文档，不可单独标识不同计算设置。

摘要使用`ope-binary64-tree-v1`：先把JSON转换为带类型的树，数字以IEEE-754 binary64大端十六进制表示（−0统一为0），对象键按Unicode码点排序，再UTF-8编码并SHA-256。普通输入仍保存为可读JSON。这样避免Python的1.0和JavaScript的1等序列化差异；Python/Node用固定向量交叉验证。

所有生产操作的结果均附带原请求、有效选项、摘要、后端名称/版本和执行耗时。TaskStore拒收摘要不匹配的结果，并继续使用generation、revision与模型ID防止迟到消息覆盖。Python CLI、HTTP、Node兼容入口和GUI经过同一调度与记录入口。

后端指纹根据当前包的源码和数据结构计算，与请求摘要共同记录计算实现和输入身份。

## 设置与视图

权威模型的`analysis.performance_options`、`analysis.compensate_options`及`analysis.wave_options`保存运行设置，参与撤销/草稿/正式保存。各操作按“模型输入＋该操作有效选项”绑定缓存；旧工程的`execution_options`仅用于导入。结果导出从已完成记录恢复选项，不把后来编辑但未计算的参数写成旧结果条件。

当前接收面是视图选择，完整追迹已含所有探测器落点，视图切换可复用它；扫描把所选探测器作为显式选项，因此切换后旧扫描失效。视图、当前计算和可导出的结果均核对对应模型与请求身份。

几何经Python确认后更新有效快照。可编辑工程按结构保存，物理参数尚未有效的工程仍能重开修正；正式计算必须通过完整物理校验。草稿恢复读取其`last_valid_project`，不以新启动的默认工程替换。连续再次编辑、重启和恢复仍保留这一有效版本；找不到可信有效版本时保存null，不伪造回退记录。

## 执行完成与优化判据

任务`completed`/`execution_status=completed`表示程序正常返回结果。`convergence`另记录converged、criterion、tolerance、gradient_max、reason。PyTorch与SciPy使用同一最终最大绝对梯度判据；SciPy的success和停止消息保留其原意，不直接充当梯度收敛。

界面明确显示“计算完成 · 优化未达到梯度阈值”或达到阈值。达到局部梯度阈值仍不证明全局最优或各场物理指标达标。旧冻结结果的原始格式保留，不重新求解来补写当前字段。

## 随包自检

```powershell
python -m ope_optics selfcheck
python -m ope_optics selfcheck --references --app-root . --out output/selfcheck.json
```

自检仅需 NumPy / SciPy 环境，不强制导入 Torch，也不需要 Node 或商业光学软件许可。`--references` 同时核对内置机器契约与随包合成示例结构；完整回归测试位于 `python_backend/tests/`。
