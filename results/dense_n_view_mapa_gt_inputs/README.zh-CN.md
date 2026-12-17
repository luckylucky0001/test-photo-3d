[English](README.md) | **简体中文**

# 作废的 MapAnything 结果（误用了真值输入）

这里是 MapAnything / MapAnything-Apache 的第一版评测结果，**不能和其他模型比较**：
HF 上的权重配置默认打开了所有几何输入（内参、深度、位姿的概率都是 1），而基准数据集给每张照片都附带了
真值射线方向（= 真值内参）和真值深度（`depth_along_ray`）。第一版评测代码用 `from_pretrained` 加载模型后
直接把整批数据喂给模型，模型因此用上了真值内参和真值深度。

2026-12-17 修正：`bench/dense_n_view_mps.py` 加载后调用 `_configure_geometric_input_config`，默认只给图像
（`--mapa-inputs images`），与其他模型同一协议；`--mapa-inputs calib` 只额外给真值内参。正式结果在
`results/dense_n_view/` 等目录重新生成。保留这些文件只为对照修正前后的差别。

部署代码 `deploy/recon.py` 走 `model.infer()`，只传图像，不受影响；房间尺寸（results/room_size*）、
Mac GPU 与 CPU 对比、端到端示例的结论也不受影响。
