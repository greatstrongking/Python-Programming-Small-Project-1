# 测试结果

环境：Python 3.14.3、numpy 2.4.3、matplotlib 3.11.1、scikit-learn 1.9.0、Pillow 12.3.0
（Windows，Matplotlib `Agg` 后端）。所有命令都在仓库根目录执行。

## 端到端测试

```bash
python -m pytest tests -q --durations=0
```

```
4 passed in 9.34s
```

| 测试 | 在测什么 | 耗时 |
| --- | --- | --- |
| `test_replay_writes_its_outputs` | 跑通 `replay.py`，写出 GIF、关键帧、曲线三件产物 | 5.63 s |
| `test_main_completed_writes_six_readable_figures` | 跑通 `main.py --completed`，6 张图非空白 | 2.72 s |
| `test_replay_reproduces_recorded_history` | 301 轮回放与 `learning_history.csv` 逐位一致 | 0.74 s |
| `test_boundary_reports_zero_petal_width_coefficient` | $x_4$ 系数为 0 时抛 `ValueError` | 0.19 s |
| 合计 | | 9.34 s（含解释器启动的墙钟 10.35 s） |

覆盖的行为：六张核心图产出且不是空白图、301 轮回放与 `data/learning_history.csv`
逐位一致、回放三件产物存在、平面 $x_4$ 系数为 0 时 `plot_boundary_3d` 抛 `ValueError`。

变异验证：把 `plot_regions` 改成抛 `NotImplementedError`，相关 2 项立刻失败；
改回后 4 项全过。

## 主流程

```bash
python main.py --completed
```

退出码 0，约 2.4 s（缓存热），6 张图全部保存：

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions
SAVED logistic_probabilities
SAVED forest_regions
SAVED forest_probabilities
SAVED boundary_3d
SAVED probability_3d
Unfinished plotting calls: 0
```

## 回放扩展

```bash
python replay.py
```

退出码 0，约 6.0 s：

```
history check: 301 epochs, max accuracy difference 0.00e+00
SAVED replay_keyframes.png
SAVED replay_curves.png
SAVED learning_replay.gif (31 frames)
best epoch 125: val 0.9556
epoch 300: train 0.9714, val 0.9111
```

## 运行产物（不入库，由脚本生成）

| 文件 | 字节 |
| --- | --- |
| `boundary_3d.png` | 191,494 |
| `forest_probabilities.png` | 67,112 |
| `forest_regions.png` | 62,128 |
| `learning_replay.gif` | 123,205 |
| `logistic_probabilities.png` | 96,777 |
| `logistic_regions.png` | 65,738 |
| `probability_3d.png` | 443,811 |
| `replay_curves.png` | 54,567 |
| `replay_keyframes.png` | 167,959 |
