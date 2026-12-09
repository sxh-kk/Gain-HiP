# LIBERO 配对动力学实验

四个 LIBERO-Object 任务分别搬运汤罐、奶油奶酪、牛奶和橙汁至篮中。两个 LIBERO-Goal 任务分别打开柜子中层抽屉和把盘子推到炉具前方。每个任务的仿真与初态均来自固定版 LIBERO。Fast-WAM 提供主集动作，OpenWAM-α 提供奶油奶酪、抽屉和盘子的独立策略来源评测。

[实验结论](../../docs/libero-experiment-results.md) · [指标与原始归档校验值](../../docs/libero-experiment-metrics.json)

## v1 采集流程

1. 从每个任务的官方初态运行冻结策略。保存首次接触前四个控制步以及首次连续两步接触时的快照、双相机图像与策略预测的 32 步动作。
2. 从每个锚点派生原动作、加速脉冲和急停恢复三种 16 步探测历史，以及不同加速度调度的 32 步查询。每条分支均复位到自己的原始锚点。同一动作分支在所有条件下发出相同指令。每个分支内物理系数恒定。
3. 执行增益取 0.70、0.85、1.00、1.15，仅缩放位移指令。任务物理系数作用于目标质量与惯量、抽屉阻尼或盘子和支撑面之间的切向摩擦。用验证初态 10–13 标定四档。去除执行增益与初速度响应后，两档高倍率的 16 次反馈及查询噪声归一化距离分别至少为 1.9 和 2.0，至少一档在 4 次反馈时达到 2.0。每档至少保留一条实际成功的候选动作或名义动作轨迹。
4. 训练用初态 20–49，验证用 10–19，测试用 0–9。训练和验证均排除两个较低增益与两个较高物理系数的四种交叉组合。测试另外包含反向再启动查询，以及仅改变初始目标速度的对照历史。全部分片均校验动作、初态、档位、观测预算和快照来源。

## 运行环境与 v1 采集

主进程使用 Python 3.11、LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`、robosuite 1.4.0 和 MuJoCo 3.3.2。策略子进程需要相应上游策略的推理依赖以及 CUDA。两个环境通过本地进程管道交换观测与动作。先准备 LIBERO 配置、策略运行环境、发布权重和配套的动作归一化统计。以下命令从仓库根目录运行，三个路径变量按实际安装位置设置。

```sh
export LIBERO_CONFIG_PATH="$PWD/.local/libero-config"
export PYTHONPATH="$PWD/.local/LIBERO:$PWD/.local/fastwam-python"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$PWD/.local/numba-cache" MPLCONFIGDIR="$PWD/.local/mpl-config"

sim_python="$PWD/.local/libero-runtime/bin/python"
wam_python="$PWD/.local/fastwam-runtime/bin/python"
wan_assets="$PWD/.local/wan-model-assets"

"$sim_python" -m experiments.libero.gainhip_libero_dataset --stage pilot \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_dataset --stage full --workers 12 \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_dataset --stage verify

"$sim_python" -m experiments.libero.gainhip_libero_dataset --stage full --source openwam --workers 12 \
  --policy-python "$wam_python"
"$sim_python" -m experiments.libero.gainhip_libero_dataset --stage verify --source openwam
```

默认使用 `.local/FastWAM`、`.local/fastwam-release`、`.local/OpenWAM`、`.local/openwam-release`。可用 `--fastwam-root`、`--checkpoint`、`--stats`、`--openwam-root` 和 `--openwam-checkpoint` 指定实际路径。使用相同设置重复 `--stage full` 可继续未完成的分片。策略权重、统计文件和分片均记录来源校验值。[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Fast-WAM 权重和统计](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705) · [OpenWAM-α LIBERO 权重](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO)

OpenWAM-α 独立评测使用 `.local/openwam-release` 中的权重，也可通过 `--openwam-checkpoint` 指定位置。仿真分片写入 `datasets/`，训练和评估结果写入 `outputs/joint_kalman/`。

## 数据字段

`datasets/libero_gainhip_v1/manifest.json` 保存试采后冻结的档位和切分。`anchors/<source>/<task>/init-XX.npz` 保存两个锚点。`<source>/<split>/<task>/init-XX.npz` 每个文件对应一个任务与初态，主要数组轴为 `[锚点, 物理条件, 动作分支, 时间, 通道]`。热身和回放使用 20 Hz 控制频率。

- `reference_obs` 提供查询的固定起点。用同物理档的 `history_action`、`history_observation` 和对应反馈预算行更新 (q(l))，再用 `reference_obs` 与 `query_action` 评估其它动作的预测。观测预算按 0、4、8、16 次顺序存入 `history_observation_mask`，其中时间索引 0 对应公共起点。
- `query_observation`、`query_truth` 和 `query_success` 可用于预测与任务成功的监督或评估。`physics_*`、`*_applied_action`、真实速度和接触信号供离线诊断。训练隐藏动力学模型时将这些字段排除在输入之外。
- `history_end_snapshot` 支持续段的联合后验评估。测试分片的 `state_perturbed_*` 与指定物理档对应的原动作历史配对，共享固定起点查询标签。

全部配额完成后，主集含 23,280 条历史和 24,960 条查询，另有 288 条历史和 288 条查询用于试采验证。OpenWAM-α 评测集计划各 720 条。实际有效分片与数量见输出目录中的 `*-summary.json`。

## 联合增益训练与验证

模型用九维位置和九维隐位移表示动态状态，另保留二维持久动力学 context。可学习转移为 $f^0_\theta+B_\theta l$，按解析雅可比传播联合协方差，再用同一个带噪位置创新做 Joseph 更新。任务 ID 和公共起点是已知条件，质量、阻尼、摩擦和执行增益只参与离线评估。训练最小化独立查询的预测 NLL。任务目标通道的平均 NLL 权重为 1，其余通道的平均 NLL 权重为 0.35。按验证初态 14–19 上 8 次反馈的 NLL 选择权重。查询从公共起点初始化动态状态，仅继承历史给出的 $q(l)$。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_train --stage all \
  --seeds 137 263 509 --fit-modes full clear_cross kl_zero
"$sim_python" -m experiments.libero.gainhip_libero_train --stage evaluate \
  --seeds 137 263 509 --fit-modes full clear_cross kl_zero --eval-splits openwam
```

同一完整权重下比较保留交叉协方差、每次观测后清除交叉协方差和关闭 (K^l) 三种推断，另用相同训练切分独立拟合消融以检验适应权重的影响。优先比较 8 次反馈的固定起点查询，报告目标终点和全程 RMSE、NLL、95% 区间覆盖、已见及未见物理组合、未见查询动作、匹配的初速度扰动。独立初态作为配对置信区间的重采样单位。输出位于 `outputs/joint_kalman/libero_v1`。

## v2 固定起点机制验证

以下步骤复用已经验收的 v1 数据和权重。`pilot` 冻结物理档位，`full` 采集正式初态，`prepare` 生成匹配训练和验证分片。`pilot` 机制评估用 v1 权重确定正式选优对照的标量，再由 `test` 使用 v2 权重评估。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_v2_dataset --stage pilot \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v2_dataset --stage full \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage prepare
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage fit
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage pilot
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage test
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage oracle

"$sim_python" -m experiments.libero.gainhip_libero_v2_decisions --split test --stage collect \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v2_decisions --split test --stage score
"$sim_python" -m experiments.libero.gainhip_libero_v2_experiment --stage decision-ablations
```

机制与选优结果写入 `outputs/joint_kalman/libero_v2`。[v2 完整报告](../../docs/libero-v2-mechanism-validation.md)

## v3 首次选优与实际任务续跑

开发集先比较重规划窗口并标定推盘摩擦。正式评分器使用单独生成的训练集拟合，再在独立测试候选池评估。各候选执行前 10 步，随后的动作由冻结 FastWAM 重规划。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_v3_decisions \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v3_push_calibration \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v3_scoring_data --split train \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v3_scoring --stage fit
"$sim_python" -m experiments.libero.gainhip_libero_v3_scoring_data --split test \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_v3_scoring --stage test
```

正式报告写入 `outputs/joint_kalman/libero_v3/scorer-test-summary.json`，真值回放归档写入同目录的 `test-replay-summary.json`。有了 v2 权重和 v3 正式回放，可以单独复算抽屉的候选差分对照。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_candidate_corrections --prepare
"$sim_python" -m experiments.libero.gainhip_libero_candidate_corrections
```

## 抽屉行程约束与配对差分监督

正式比较在 20 个新抽屉初态上运行。v2 训练分片用于微调，v3 评分训练分片用作这轮实验的开发集。`diagnose` 在开发回放上比较原始冻结模型与只加逐步限制的冻结模型。`fit` 使用相同 v2 权重初始化，以相同预算分别拟合有界轨迹损失和额外加入差分监督的版本。`evaluate` 读取验收后的新初态回放。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair_data --prepare
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair --stage prepare
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair --stage diagnose
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair --stage fit
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair_data \
  --policy-python "$wam_python" --model-base "$wan_assets"
"$sim_python" -m experiments.libero.gainhip_libero_drawer_repair --stage evaluate
```

正式结果写入 `outputs/joint_kalman/libero_drawer_repair/fresh-evaluation.json`。拟合使用 CPU，`--seed` 可指定单个种子复跑。仓库中的[指标汇总](../../docs/libero-experiment-metrics.json)记录用于报告的汇总指标和来源校验值。仿真回放、策略和训练检查点由上述运行环境生成或提供。

## 200 初态抽屉配对选优

复用上一节的有界轨迹模型检查点、v2 训练分片和 v3 开发分片。仅开发集参与选择排序损失权重和检查点。正式集使用新初态，在每个稳定接触快照上用两档执行增益回放同样八条候选。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision_data --prepare
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision --stage prepare
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision --stage fit
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision --stage select
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision_data \
  --policy-python "$wam_python" --model-base "$wan_assets" --workers 4
"$sim_python" -m experiments.libero.gainhip_libero_drawer_decision --stage evaluate
```

采集和拟合可以并行。`evaluate` 需要验证完成的 200 初态分片及封存的检查点。各拟合版本内使用相同权重，评估正确配对的动力学后验、零反馈、共同修正和交换两档增益的后验。主指标是实际第 32 步目标开度的平方误差相对同池最优的差，按原始初态进行配对重采样。协议、选模记录与正式结果写入 `outputs/joint_kalman/libero_drawer_decision/`。

## LIBERO-16 变物理示范及配对采集

`gainhip_libero_collection_config` 固定四套的 16 个任务、每任务 10 档训练物理和共同初态种子。`gainhip_libero_collect` 使用固定版本的 BDDL 重新采样初态。专家在每一档实际物理下闭环执行。配对分支从共同快照恢复，在不同物理下逐步执行同一组指令。成功示范与配对分支均记录动作前后的反馈。`action_is_expert` 标记专家接管后的监督步。

使用前面指定的 LIBERO、robosuite 1.4.0 和 MuJoCo 3.3.2。仿真环境还需要 SciPy、Matplotlib 和 `imageio-ffmpeg`。配置 `PYTHONPATH`、`LIBERO_CONFIG_PATH` 和 EGL 后，可以先做带双相机的抽屉验收。

```sh
python -m experiments.libero.gainhip_libero_collect --output "$collection_root/drawer-pilot" \
  --tasks open_the_middle_drawer_of_the_cabinet --split pilot \
  --regular-per-config 1 --recovery-per-config 1 --paired-families 1 \
  --max-families 20 --pair-video --decode-video
```

验收成功后，用独立训练输出目录创建全量清单并启动采集。

```sh
python -m experiments.libero.gainhip_libero_collect --output "$collection_root/train" --plan-only --pair-video
python -m experiments.libero.gainhip_libero_collect --output "$collection_root/train" \
  --pair-video --workers 4 --render-devices 0 1 2 3
python -m experiments.libero.gainhip_libero_collect --output "$collection_root/train" \
  --verify-only --decode-video --workers 4
```

每条记录由 `steps.npz`、`record.json` 和可选的 `rgb.mp4` 组成。原始视频的左、右半幅依次是外部与腕部相机。每个控制步对应一个命令，另有一个初始观测帧，因此视频及观测序列均长 `T+1`。物理参数、仿真目标状态和实际施加的命令用于离线诊断。清单校验目标配额，`verification.json` 单独报告已采集并校验的实际数量。以相同设置重跑可以跳过已保存的回合，增加 `--max-families` 会继续使用既定种子序列补采。

使用 `gainhip_libero_joint_train` 从首步联合优化完整轨迹与配对查询。运行命令、初态族划分和留出集对照见 [LIBERO-16 联合训练](../../docs/gainhip-joint-training.md#运行-libero-16-联合训练)。

## 原生任务的闭环开发筛查

每项工况默认从 12 个新采样的 BDDL 初态运行冻结 FastWAM，按原生任务成功条件结算。先执行发布配置的预热，再执行同一初态共用的首个无补偿动作块。每个初态采 7 条真实轨迹，名义档运行底座，两个扰动档各运行底座、固定低档补偿和固定高档补偿。已知参数的成绩读取各扰动档对应的固定补偿轨迹。`plate-friction` 将盘子与台面之间的切向摩擦缩放为 0.80 或 1.25 倍，补偿规则在检测到接触后按假设摩擦倍数的平方根缩放平面指令。`bowl-rotation` 将抓放任务的平面指令旋转 ±12°，补偿规则对指令施加假设角度的逆旋转。

```sh
"$sim_python" -m experiments.libero.gainhip_libero_pilot_collect \
  --output "$collection_root/paper-pilot" \
  --panel plate-friction --panel bowl-rotation --families 12
```

沿用上文的 LIBERO、EGL 和 FastWAM 运行环境。可用 `--policy-python`、`--fastwam-root`、`--checkpoint`、`--stats` 和 `--wan-model` 指定策略资源。`--video` 额外保存双相机视频。多卡可对同一输出和工况使用相同的 `--shards`，每个进程传入不同的 `--shard-index`。重复相同命令可继续未完成的初态。

每项工况保存 `manifest.json`、`records/family-*/result.json` 和 `summary.json`。逐分支记录包含初态和探测快照的关联、计划、下发与实际施加的动作、反馈、接触和成败。汇总报告名义成功、各扰动档的救回与回退、以及同一初态在两档均成功的数量。开发筛查用这些指标决定哪些工况值得补采训练示范，摩擦臂给出该补偿规则的实测效果。

### 十步反馈辨识抓放任务的旋转方向

默认采集 24 个训练初态和 8 个验证初态。每个初态在 ±12° 下执行相同的 10 步探测，再从探测前的共同快照重放两条 16 步查询。拟合从 Full 种子 137 的检查点出发，按验证集的方向准确率选择后验读出。最后用种子 `20261211` 采集 12 个新初态作留出评估。

```sh
rotation_root="$collection_root/rotation-10"
joint_python="/gaozt-test1/sxh/Gain-HiP/runtime/joint-training-venv/bin/python"

"$sim_python" -m experiments.libero.gainhip_libero_rotation_data \
  --output "$rotation_root/train-data"
"$joint_python" -m experiments.libero.gainhip_libero_rotation_fit \
  --data "$rotation_root/train-data" --output "$rotation_root/fit"
"$sim_python" -m experiments.libero.gainhip_libero_pilot_collect \
  --panel bowl-rotation --direction-fit "$rotation_root/fit" \
  --root-seed 20261211 --output "$rotation_root/test"
```

Gain-HiP 在续跑前只用前 10 步的指令和返回观测估计旋转方向，幅值固定为 12°。评分读取该判断对应的固定逆旋转轨迹，沿用同一冻结 FastWAM，整个流程无 ADM。用同一段历史计算下发平面指令与实测末端位移的二维叉积，作为方向辨识基线。`test/bowl-rotation/summary.json` 同时报出冻结底座、固定补偿、真实方向补偿和两种辨识组的原生成败。

扩大评估时，为 `bowl-rotation` 和 `milk-rotation` 各自采集、拟合并留出新初态。下面的两项评估可以分别分片执行。最终报告按任务分层重采样初态族，汇总双档原生成功率的配对差值。

```sh
for panel in bowl-rotation milk-rotation; do
  "$sim_python" -m experiments.libero.gainhip_libero_rotation_data \
    --panel "$panel" --families 52 --train-families 40 --root-seed 20261212 \
    --output "$rotation_root/train-data/$panel"
  "$joint_python" -m experiments.libero.gainhip_libero_rotation_fit \
    --data "$rotation_root/train-data/$panel" --output "$rotation_root/fit/$panel"
  "$sim_python" -m experiments.libero.gainhip_libero_pilot_collect \
    --panel "$panel" --direction-fit "$rotation_root/fit/$panel" \
    --families 24 --root-seed 20261213 --output "$rotation_root/test"
done
"$joint_python" -m experiments.libero.gainhip_libero_rotation_report --run "$rotation_root"
```
