# MTS3 状态增益诊断

这里保留在 MTS3 公共 Franka Kitchen 数据上运行的 `kz_exp.py` 和 `kz_diagnose.py`。使用单独的 MTS3 checkout，按其说明安装依赖和放置处理后的 Kitchen 数据。

从 Gain-HiP 仓库根目录运行以下 PowerShell 命令。先建立参考 checkout，再将 Gain-HiP 的增益实现和两个诊断入口复制到对应目录。

~~~powershell
git clone https://github.com/ALRhub/MTS3.git ..\MTS3-reference
git -C ..\MTS3-reference checkout --detach ab971c0ec43df7664c4b727ca69d5b8dd0cab5da
git -C ..\MTS3-reference apply --unidiff-zero ../Gain-HiP/integrations/mts3/preserve_update_batch.patch
Copy-Item -LiteralPath .\agent\worldModels\gaussianTransformations\joint_kalman.py,.\agent\worldModels\gaussianTransformations\state_gain.py -Destination ..\MTS3-reference\agent\worldModels\gaussianTransformations
Copy-Item -LiteralPath .\integrations\mts3\kz_exp.py,.\integrations\mts3\kz_diagnose.py -Destination ..\MTS3-reference\experiments\frankaKitchen
~~~

在 MTS3 的 Python 环境和仓库根目录运行下面两个入口。默认路径为 `dataFolder/mts3_datasets_processed/kitchenData.pkl`，也可以传入 `--data`。

~~~shell
python -m experiments.frankaKitchen.kz_exp
python -m experiments.frankaKitchen.kz_diagnose
~~~
