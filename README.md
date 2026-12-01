# Gain-HiP

Gain-HiP 用有限执行反馈更新状态与隐藏动力学的联合高斯 belief。动作条件转移以 <img src="docs/math/nominal-and-context.svg" alt="f_\theta^0(z,a)+B_\theta(z,a)l"> 预测状态，保留完整的状态–动力学交叉协方差，再用同一个观测创新更新两部分后验。固定起点查询用 <i>q</i>(<i>l</i>) 检验跨动作迁移，闭环续段从完整 <i>q</i>(<i>z</i>, <i>l</i>) 预测并重选动作。

## 环境

主流程使用 Python 3.12，CPU 可运行。测试环境为 Python 3.12.7、PyTorch 2.12.0、NumPy 1.26.4 和 MuJoCo 3.3.7。

~~~shell
python -m pip install -r requirements.txt
~~~

## 运行实验

**线性高斯真值对照。** 逐步核对联合先验、状态与动力学增益、完整后验协方差。

~~~shell
python -m experiments.joint_kalman_exp --trajectories 256
~~~

**学习式低维实验。** 观察方向选择性以及保留交叉协方差的作用。

~~~shell
python -m experiments.joint_kalman_learn_exp
python -m experiments.joint_kalman_cross_ablation_exp
~~~

**Franka Kitchen v1。** 从仓库根目录把官方 Kitchen 仿真资产放到同级的 `kitchen_official_assets` 目录。只需下列两个路径，资产版本与实验一致。Franka 的关节位置目标通过物理接触驱动微波炉门。

~~~shell
git clone --filter=blob:none --no-checkout https://github.com/Farama-Foundation/Gymnasium-Robotics.git ../kitchen_official_assets
git -C ../kitchen_official_assets sparse-checkout init --cone
git -C ../kitchen_official_assets sparse-checkout set gymnasium_robotics/envs/assets/kitchen_franka gymnasium_robotics/envs/franka_kitchen
git -C ../kitchen_official_assets checkout --detach b013fad82a119790206d26fdbb2b8fec71f2d142
~~~

采集器先跑验证档位小样并冻结清单，随后按清单生成训练、验证和测试分片。训练和评估共用生成的同一份数据。

~~~shell
python -m experiments.frankaKitchen.gainhip_kitchen_dataset --stage pilot
python -m experiments.frankaKitchen.gainhip_kitchen_dataset --stage full --workers 4
python -m experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp --stage fit --seed 137
python -m experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp --stage fit --seed 263
python -m experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp --stage fit --seed 509
python -m experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp --stage heldout
python -m experiments.frankaKitchen.gainhip_kitchen_formal_v1_exp --stage prior-diagnostic
python -m experiments.frankaKitchen.gainhip_kitchen_v1_closed_loop_exp --workers 6
~~~

数据写入 `datasets/kitchen_gainhip_v1`，权重和评估写入 `outputs/joint_kalman`。已有 v1 数据时，可用 `--dataset` 指向其冻结清单所在目录。

**LIBERO 六任务配对动力学数据。** 采集器用冻结 WAM 在官方任务中定位接触锚点，再从同一快照重放不同隐藏动力学和动作分支。[采集流程、运行方式和字段说明](experiments/libero/README.md)

## 实验结果

从低维精确后验到 Kitchen v1 正式闭环，逐项列出 4.1–4.5 的验证结果、对照设置和仍待验证的结论。[实验报告](docs/experiment-results.md) · [指标汇总 JSON](docs/experiment-metrics.json)

LIBERO 上，执行反馈改善了固定起点的动作终点预测。加入抽屉真实行程后，候选动力学响应的相对预测改善。200 个新抽屉初态上，正确配对的后验胜过交换两档增益的后验。相对零反馈和共同修正的选优收益仍随种子变化。[LIBERO 实验结论](docs/libero-experiment-results.md) · [LIBERO 指标 JSON](docs/libero-experiment-metrics.json)

正式数据有 30 档阻尼，按 16/6/8 档划分训练、验证和测试，共 4,480 条探测历史和 6,720 条固定起点查询。每条探测历史附完整续段快照。使用训练集经验先验，3 次增加到 6 次反馈时，固定起点查询终点 RMSE 从 0.00793 降到 0.00691 rad。以实际门角评估开门闭环时，开幅 MAE 从 0.005202 降到 0.005151 rad，平方任务成本平均下降 1.69%。这个闭环结果取三个模型和两个开幅目标。

`agent/worldModels/gaussianTransformations` 放联合预测和 Joseph 更新，`experiments/frankaKitchen` 放采集、训练、机制消融和闭环入口，也保留阻尼与惯量的双动力学特性实验。Kitchen 中的正向跨动作结果覆盖单一隐藏阻尼。惯量实验的跨动作响应仍待改善。

本项目的早期 Kitchen 状态增益诊断以 [MTS3 的 ab971c0 版本](https://github.com/ALRhub/MTS3/tree/ab971c0ec43df7664c4b727ca69d5b8dd0cab5da) 为参考。具体接入见 [MTS3 可选集成](integrations/mts3/README.md)。
