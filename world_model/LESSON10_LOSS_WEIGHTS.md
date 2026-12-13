# 第十课补充：检验损失权重的作用

## 为什么怀疑这个因素

原模型预测标准化增量z，物理增量d=z*sigma+mu。对同一个物理误差e，标准化MSE贡献为(e/sigma)^2。narrow与expanded的dx训练标准差约0.132、1.127米，0.1米误差因此分别贡献约0.572、0.00787，相差约73倍（还未乘全体样本和输出维度的平均因子）。

这说明物理权重改变了，不说明它已被证明是原域位置退化的唯一原因。

## 预先固定的2×2×3实验

数据组narrow/expanded × 损失native/common_reference × 初始化seed0/1/2，共12次重新训练。每次都执行且保存第300次更新，不选择最佳验证检查点。旧模型按各自验证损失选择，有的保存252/254轮，不能直接拿来当固定300轮对照，因此本轮12个单元都从头训练。

- native：沿用mean((z_hat-z)^2)。
- common_reference：mean(((z_hat-z)*sigma_arm/sigma_reference)^2)。
- sigma_reference：只用原始63条训练转移的Y标准差拟合，dx约0.165800米，六个输出各有自己的参考尺度。

两组输入/输出的均值与标准差仍保持各自原值。只改变损失计算，不把两组输出强制改成同一标准化表示。模型结构、原始初始化、数据、Adam、学习率0.001和300次更新一致。每个数据组、每个seed内，两个损失版本的初始权重和scaler逐项核对。

共同权重来自旧训练分布，是明确的实验选择，不是唯一中立的权重。这里没有把米、m/s、无量纲方向误差不加权地混加。

## 执行

```powershell
.\.venv\Scripts\python.exe -B world_model\step10_loss_weights.py --stage prepare
.\.venv\Scripts\python.exe -B world_model\step10_loss_weights.py --stage run
.\.venv\Scripts\python.exe -B world_model\step10_loss_weights.py --stage inspect
```

已经实际运行后，只执行inspect即可。结果位于artifacts/step10/loss_weights，旧检查点与旧报告不修改。主比较仍使用已知共同开发验证集，验证只在更新结束后算物理误差，不选检查点、不读取新保留场景结果。

先比较同一个数据组、同一个seed的native和common_reference；再看各损失下expanded−narrow的原域位置差距。差距缩小只说明该干预在固定预算下改变了现象，并非证明容量、覆盖、优化等因素无关。若有速度或朝向代价，也须一起报告。

固定300轮与此前“训练300轮再选最佳验证检查点”是不同协议，不能把两批数字混在一起当单一因素对照。本轮内部使用统一协议才是有效对照。共同物理权重也会改变优化条件与有效梯度规模，这属于本次干预效果，不等于已隔离纯粹的表示或优化机制。
