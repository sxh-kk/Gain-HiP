# 未知旋转幅度闭环开发实验

黑碗放盘与牛奶放篮各用了 12 个新测试初态。训练角度为 ±6°、±12°、±18°，测试角度为 ±9°、±15°。各方法共享前 10 步探测，之后使用同一冻结 FastWAM 续跑。双档成功指同一初态在正负两档都完成原生任务。

| 方法 | 双档成功 | 角度 MAE |
| --- | ---: | ---: |
| 冻结 FastWAM | 6/24 | — |
| Gain-HiP 十步角度读出 | 19/24 | 1.83° |
| 校准末端位移估计 | 21/24 | 0.64° |
| 只估方向，固定补偿 12° | 20/24 | 3.00° |
| 按真实角度补偿 | 20/24 | — |

全部 264 条轨迹的复核统计位于 [verification.json](verification.json)。[protocol.json](protocol.json) 记录测试种子及代码、模型和场景的 SHA-256。两项任务的拟合记录位于 [黑碗放盘](fit/bowl-rotation/report.json) 和 [牛奶放篮](fit/milk-rotation/report.json)。

## 在原实验环境复跑

将本目录的六个 Python 和 Shell 脚本复制到实验机上的一个新运行目录，从该目录执行下列命令。按机器的路径调整复制后的 `env.sh`。该文件引用 LIBERO、FastWAM 和上一轮 ±12° 实验的训练与开发快照。采集用 collection 环境，拟合与复核用 joint-training 环境。原始轨迹、模型权重与虚拟环境保存在实验机。

```bash
source ./env.sh
mkdir -p "$angle_run/logs" "$angle_run/tmp"
for panel in bowl-rotation milk-rotation; do
    "$angle_runtime/collection-venv/bin/python" -B "$angle_run/collect_angles.py" \
        --panel "$panel" --source "$angle_source/train-data/$panel" \
        --output "$angle_run/train-data/$panel"
done
bash "$angle_run/run_eval.sh"
"$angle_runtime/joint-training-venv/bin/python" -B "$angle_run/audit_angles.py" --output "$angle_run"
```
