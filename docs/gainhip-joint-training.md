# Gain-HiP 联合训练方案

从第一轮联合训练同一个 Gain-HiP。完整常规和恢复轨迹提供全回合的单步动力学监督，配对查询提供跨动作监督。训练完成后冻结 Gain-HiP，从每条专家轨迹自己的历史缓存动力学后验，供 ADM 调制冻结 FastWAM。整体架构见 [实施蓝图](../blueprint.md)。

```mermaid
flowchart TB
    subgraph STEP["完整轨迹 · 单步监督"]
        A["常规和恢复示范"] --> B["由执行历史得到联合 belief"]
        B --> C["给定当前已发指令<br/>预测下一步低维观测"]
        C --> D["用真实观测计算 L_step<br/>再更新 belief 并继续递推"]
    end
    subgraph QUERY["配对回放 · 跨动作监督"]
        P["16 步 probe 的指令和实际反馈"] --> Q["提取动力学后验 q(l)"]
        Q --> R["从公共锚点重新初始化状态<br/>继承探测的 q(l)"]
        R --> S["给定 query 的 32 条指令<br/>连续展开预测"]
        S --> T["对照 32 步实测观测计算 L_query"]
    end
    D --> H["L = L_step + λ L_query"]
    T --> H
    H --> G["一次反向传播<br/>更新同一个 Gain-HiP"]
    G --> V["留出初态上的两项预测验收"]
    V --> F["冻结 Gain-HiP 并缓存专家轨迹的 belief"]
```

## 数据拆分和组批

- 按任务和初态族 `family` 划分训练、开发和测试。一个初态族的所有物理档、锚点、示范和回放分支一起划入同一集合。观测归一化统计只从训练集计算。未见物理实验用未进入任一训练阶段的物理设置和独立初态。
- 每次优化从两个数据流各抽一个 batch。完整轨迹 batch 取 `regular` 和 `recovery`，使用各轨迹自己的 `issued_action` 与 `sim_observation`。可以按阶段采样窗口，窗首承接当前回合此前历史的联合后验和固定初始参考观测。
- 配对 batch 按任务、`family`、物理档和锚点匹配 `probe_*` 与 `query_*`。每个匹配组有两条探测和两条查询，共四对。可以对每条探测滤波一次，再批量预测两条查询，对四对损失取平均。例行输入使用已发指令。物理真值、`applied_action` 和成功标记用于匹配、分组及离线诊断。
- LIBERO-16 当前的 `sim_observation` 含从 MuJoCo 读取的目标状态。首轮以仿真状态反馈开展辨识和闭环验证。纯 RGB 或真机版本需要使用部署时可获得的因果状态估计。

## 完整轨迹的单步损失

在回合起点初始化联合先验。用截至观测 $o_t$ 的历史得到 $q(z_t,l\mid\mathcal H_t)$，输入已发指令 $a_t$ 预测下一步低维观测的均值和方差。**先用预测与实测 $o_{t+1}$ 算损失，再用 $o_{t+1}$ 更新联合后验。** 继续这个过程，覆盖接近、接触、操作、恢复和收尾。

一条 $T$ 步轨迹用 `issued_action[0:T]` 和 `sim_observation[0:T+1]`，预测标签对齐 `sim_observation[1:T+1]`。只对回合内有效步算损失。扰动前缀的实际交互同样提供动力学监督，`action_is_expert` 用于后续 ADM 的动作损失掩码。现有 [`filter_history`](../experiments/libero/gainhip_libero_model.py#L186) 返回每步测量更新前的预测均值与方差。

## 配对查询的跨动作损失

对同一个匹配组，先用 `probe.issued_action[0:16]` 和 17 个观测滤波，取二维动力学边缘后验 $q(l)$。从 `query.sim_observation[0]` 对应的公共锚点重新初始化状态部分，继承 $q(l)$ 的均值和协方差。使用 [`query_predictions`](../experiments/libero/gainhip_libero_model.py#L260) 的固定起点路径，按 `query.issued_action[0:32]` 展开预测。

真实查询观测 `query.sim_observation[1:33]` 是训练标签。整段展开保持开环，查询观测在展开结束后用于算损失。按同一后验预测两条查询时，每条查询都从公共锚点单独开始。查询固定覆盖锚点后的 32 步，达到原生成功条件的查询也按逐步实测结果结算。专家轨迹提供任务其余阶段的单步监督。

## 联合优化

两路损失均采用归一化观测的高斯边缘 NLL。对一步的第 $j$ 个坐标，预测均值、方差记为 $\hat\mu_j,\hat v_j$，实测值记为 $y_j$：

$$
\ell_j=\tfrac12\left[\frac{(y_j-\hat\mu_j)^2}{\hat v_j}+\log\hat v_j\right].
$$

首版沿用 [已有通道加权](../experiments/libero/gainhip_libero_train.py#L101)。抽屉主监督用开度，推盘和搬运主监督用目标物体三维位置，其余坐标的平均 NLL 乘 `0.35` 作辅助。每一路各自按有效预测步取平均，再优化 $L=L_{\mathrm{step}}+\lambda L_{\mathrm{query}}$。首轮从 $\lambda=1$ 开始，在开发集检查两个损失的尺度和跨动作效果。

一次优化同时更新共享的转移参数，包括 $f_\theta^0$ 与 $B_\theta$。状态增益和动力学增益由传播后的联合协方差计算。配对损失的梯度经过查询展开和探测滤波传回模型。当前实现两路从第一步联合优化，完整回合批内补齐，补齐步不计入损失。若后续确需控制训练数值稳定性，可以把查询长度课程学习作为独立实验。

## 检查点选择

每轮训练结束后，在完整开发集计算匹配 probe 后验的 32 步查询 NLL。所有实验以这一指标的最小值保存 `best.pt`。训练仍用 $L_{\mathrm{step}}+\lambda L_{\mathrm{query}}$ 更新同一个模型。开发集单步 NLL 和查询终点 RMSE 单独记录。

## 论文验证 · 执行反馈与动力学辨识

检验 Gain-HiP 能否从执行反馈中提取与当前物理条件相关、可用于预测另一条动作序列的信息。冻结检查点后，对同一个查询固定起点、已发指令和真实观测，只替换初始化时的动力学分布。

| 条件 | 用于查询的动力学分布 |
| --- | --- |
| `prior` | 回合初始先验，交互预算为 0 步。 |
| `matched` | 用同任务、同初态族、同物理档和同锚点的 16 步 probe 推断的后验。 |
| `swapped` | 用同任务、同初态族、同锚点和同动作变体下另一物理档的 16 步 probe 推断的后验。 |

保存三项原始 NLL、32 步轨迹 RMSE、终点 RMSE 和 95% 区间覆盖率。匹配查询 NLL 衡量绝对预测质量。两个有符号 NLL 收益各自计算和报告，正值表示匹配后验的误差更低。

$$
\Delta_{\mathrm{prior}}=\mathrm{NLL}_{\mathrm{prior}}-\mathrm{NLL}_{\mathrm{matched}},\qquad
\Delta_{\mathrm{swap}}=\mathrm{NLL}_{\mathrm{swapped}}-\mathrm{NLL}_{\mathrm{matched}}.
$$

第一个差值衡量实际交互反馈的预测收益，第二个差值衡量物理档匹配的收益。每个任务内，先对同一个初态族的全部共同查询分别计算各条件的平均 NLL，再在族内求差。任务内对初态族等权平均，随后对任务等权平均。置信区间用按任务分层的初态族配对 bootstrap，固定种子为 `137`，重采样 `10,000` 次。同一次抽样复用同一族索引计算两个收益，报告 95% 百分位区间。区间描述冻结检查点在留出初态族上的抽样不确定性。正式评估遍历整个拆分。批量截断的评估保留已读取样本的分数和收益，置信区间留空。每个参与任务至少需要两个初态族才能估计区间。

先用开发集固定配置，再在独立留出初态上报告三项原始分数及两个收益。当前 LIBERO-16 的拆分检验已见物理档下的新初态。0、4、8、16 步连续交互预算用同一个冻结检查点另做反馈长度消融。完整轨迹的单步误差可按接近、接触、操作和收尾阶段查看。通过预测验收后，独立递推每条专家轨迹的后验缓存，核对离线缓存和在线逐步更新的一致性，再交给 ADM。 [反馈长度消融 TODO](../todo.md)

### 任务条件执行增益读出

冻结基线 `gpu0-baseline/best.pt`（第 41 轮，3,608 次更新）。Gain-HiP 用 16 条已发指令和相应的 17 帧仿真观测计算动力学后验。离线读出器预测三档执行增益 `0.85`、`1.00`、`1.15`，即仿真器在裁剪前施加到归一化指令前三维平移分量的倍率。任务条件读出器按任务使用各自的线性系数，在训练集拟合，在开发集按分类 NLL 选择正则强度。完整后验用二维均值、两个对数方差和 Fisher 变换后的相关系数表示。测试覆盖 16 个任务、48 个留出初态族和 1,728 条探测，每组平衡覆盖三档增益和三档任务物理倍率的九种组合。[仿真增益验收](../experiments/libero/gainhip_libero_collect.py#L419)

| 读出器输入 | 三档增益准确率 | 95% 区间 |
| --- | ---: | ---: |
| 任务 ID + 后验均值 $\mu^l$ | 87.67% | [85.01%, 89.35%] |
| **任务 ID + 完整动力学后验 $q(l)$** | **91.38%** | **[90.51%, 92.30%]** |
| 任务 ID + 完整动力学后验 + 归档锚点 | 97.51% | [94.79%, 99.13%] |
| 仅背景信息（任务 ID、锚点、探测变体、初始观测和已发指令） | 33.33% | [33.33%, 33.33%] |

区间按任务分层重采样初态族，使用 5,000 次 bootstrap。每个初态族的物理档和探测变体一起重采样。背景信息在每组九档物理配置中相同，三分类机会水平为 33.33%。

**91.38% 是无需锚点标签的主结果。** 它支持在本次冻结检查点上，从单条 16 步探测的后验与任务 ID 读出留出初态下的已见执行增益档位。接触前和接触两个锚点是采集时指定的探测起点，任意时刻的在线窗口需要单独评估。Gain-HiP 在线沿用任务 ID 和回合初始参考观测，逐步把已发指令和返回观测用于更新联合后验。该读出是离线物理诊断，32 步查询用 NLL 和 RMSE 衡量动作条件预测效果。[锚点构造](../experiments/libero/gainhip_libero_collect.py#L204) · [在线递推接口](../blueprint.md#模型接口)

结果、检查点哈希和读出拟合配置保存在 `/gaozt-test1/sxh/Gain-HiP/runs/gainhip-latent-readout-2A-linear-context.nMbffkBh/report.json`。

## 运行 LIBERO-16 联合训练

从仓库根目录执行。以下命令使用支持 CUDA 的 PyTorch 环境，按开发集匹配查询 NLL 保存检查点。

```bash
python -m experiments.libero.gainhip_libero_joint_train \
  --dataset /gaozt-test1/sxh/Gain-HiP/datasets/libero-gainhip-16 \
  --output /gaozt-test1/sxh/Gain-HiP/runs/gainhip-joint-libero16 \
  --device cuda --stage fit --query-weight 1.0
```

- 默认使用 manifest 的全部任务，各任务按初态族约 `70/15/15` 划分。用 `--tasks` 传入任务名可做子集实验。每个轮次默认执行两路 batch 数中的较大值，较短的一路重新打乱继续取样。
- `splits.json` 保存实际任务顺序和初态族，`learning.json` 保存训练和开发损失，`best.pt` 保存开发集最佳权重、观测归一化和滤波参数。用同一数据和划分执行 `--stage evaluate --eval-split validation` 生成 `evaluation-validation.json`，配置固定后用 `--eval-split test` 生成 `evaluation-test.json`。`--stage evaluate` 默认评估所有启用的留出拆分并写入 `evaluation.json`。
- 可重复传入 `--save-epoch 12 --save-epoch 24`，在各轮开发集评估后保存 `epoch-12.pt` 和 `epoch-24.pt`。`best.pt` 仍按开发集匹配查询 NLL 保存最佳轮次。
- `--max-updates 4200` 限制累计优化器更新数。设置足够的 `--epochs` 后，训练只在末轮截短到第 4,200 次更新，末轮仍执行完整开发集评估。训练日志、`learning.json` 和检查点均记录累计更新数。
- 评估报告在 `query` 和 `query_by_family` 保存各条件原始分数，在 `query_gains_by_family` 保存族内差值，在 `paired_query_gains` 保存跨任务平均收益和置信区间。匹配项使用 16 步反馈。
- 观测使用归档的原始仿真数值。滤波器沿用固定观测标准差 `1.5 mm` 和手指通道 `0.4 mm` 作为观测模型假设，训练过程直接读取归档值。长程搬运的目标位置指标只对应第一阶段目标物体。
- `--device cpu --epochs 1 --steps-per-epoch 2 --eval-batches 2` 可用于冒烟测试。正式评估应遍历整个留出集。
