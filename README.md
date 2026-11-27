# 假肢控制数据准备工作区

当前流程为“原始数据 → 运动重建 → sEMG预处理与对齐 → 训练数据准备 → 运动解码基线”。老方法输出12个关节坐标，新方法输出7个功能性旋转坐标；角度均为模型估计，须结合逐角质量、同步证据和方法限制使用。

## 安装与运行约定

两位受试者各自CNN-LSTM解码综合排名前25任务的肌肉通道消融配置位于 `configs/motion_decoding/experiments/muscle_top25/`，包含6特征CNN-LSTM及主配置三特征Ridge各14组；需要既有 `v002_hu2018_with_rest` 肌电及 `v002_anchored7` 同步结果。临时脚本顺序调用现有训练入口，输出到 `outputs/TUM/motion_decoding/experiments/muscle_top25/<条件>/<模型>/`，不覆盖旧实验；失败即停止。可在pt环境中手动运行：

```powershell
python tmp_run_top25_muscle_ablation.py --list
python tmp_run_top25_muscle_ablation.py --check-data
python tmp_run_top25_muscle_ablation.py
```

分组、缺失记录与评价范围见[配置指南](configs/运动解码配置指南.md#两位受试者前25任务肌肉消融)。

```powershell
conda activate pt
python -m pip install -r requirements.txt
```

后续所有Python代码的运行、测试、训练和评估统一使用conda环境 `pt`；以下命令均在该环境中、项目根目录下运行。也可使用 `conda run --no-capture-output -n pt python ...`。入口按自身位置定位项目根目录，也可从其他目录通过脚本绝对路径启动；默认数据和结果路径仍相对项目根目录，显式传入的相对路径相对当前工作目录。完整参数使用对应入口的 `--help` 查看。

## 运动重建

| 方法 | 主要入口 | 正式结果（位于outputs/TUM/reconstruction/） |
|---|---|---|
| 老方法12坐标 | `scripts/reconstruct_angles.py` | `legacy_g99/` |
| 新方法v002姿态约束 | `scripts/reconstruct_tum_native.py` | `tum_native/v002_anchored7/` |

输入为 `datasets/TUM/TUM/`。老方法532条正式结果为冻结基线，重跑必须指定独立 `--output`；先做自检和小范围验证。新方法须显式选择试验或 `--all`，输出冲突时使用独立 `--output-root`。新方法仅维护v002，不支持 `--replace`，冲突时须另选输出目录。

```powershell
# 老方法自检，不计算真实试验
python scripts/reconstruct_angles.py --self-check
# 老方法：独立目录，仅处理第1人（当前入口不支持按试验选择）
python scripts/reconstruct_angles.py --algorithm legacy_g99 --subjects 1 --output outputs/TUM/_checks/legacy_g99_reruns/experiment_001
# 新方法v002：小范围处理
python scripts/reconstruct_tum_native.py --subjects 1 --trials 43 45 --workers 2 --emg
# 新方法v002：明确选择全量处理
python scripts/reconstruct_tum_native.py --all --workers 2 --emg
```

老方法输出 `ik_angles.npz`、`ekf_angles.npz`、`report.json`，同步成功时另有 `emg_aligned_distal.npz`；新方法输出 `reconstruction.npz`、`report.json`，可用时另有 `emg_aligned_native.npz`。内部单位为m、rad、s，原始标记按官方mm说明转换为m。

新方法肌电对齐保留所有已计算的有限角度，质量位和 `relative_valid` 仅作独立质量说明；`finite_valid` 标记数值可用性。更新已有同步文件可运行 `python scripts/reconstruct_tum_native.py --all --workers 2 --realign-emg-only`，仅替换同步NPZ及报告并保留编号备份，不重新标定或求解运动。

配置分别位于 `configs/motion_reconstruction/legacy_g99/` 和 `configs/motion_reconstruction/tum_native/v002.json`。模型、参数、质量及版本差异见[老方法运动重建](docs/老方法运动重建.md)和[新方法运动重建](docs/新方法运动重建.md)。比较规则与整体统计见[新方法运动重建](docs/新方法运动重建.md#新老方法趋势比较)，数据选择证据见[排名文档](docs/数据选择与角度解码排名.md)。

## sEMG预处理

默认版本为 `v002_hu2018_with_rest`，导出十个主要肘、前臂和腕肌肉通道的Task 0放松姿态与Task 1–30运动记录；归一化峰值只由每人的运动记录计算。v001继续保留。

```powershell
python scripts/preprocess_emg.py --self-check
# 小范围验证：仅所选试验参与归一化，不能当作正式全量结果
python scripts/preprocess_emg.py --subjects 1 --limit-trials 2 --output outputs/TUM/_checks/emg_preprocessed
# 正式处理全部有效EMG任务记录
python scripts/preprocess_emg.py
# 显式选择旧版本
python scripts/preprocess_emg.py --config configs/emg_preprocessing/v001_hu2018.json
```

输入为TUM原始EMG与任务表，配置在 `configs/emg_preprocessing/`，结果固定保存到 `outputs/TUM/emg_preprocessed/<版本>/`，下接受试者和试验目录，不增加时间戳层；替换时保留编号备份。滤波、通道映射、输出字段和归一化泄漏边界见[肌电预处理](docs/肌电预处理.md)。

## 运动解码

默认数据为受试者001按CNN-LSTM解码综合排名选出的前6类动作：Task 13、15、2、20、17、12。十通道、200 ms窗口、10 ms步长、四自由度joint输出。重复1、2双向验证，合并重拟合后评估重复3。角度有效窗口3696／3919／3875，速度3675／3894／3860。

各模型仅维护一个主配置：`configs/motion_decoding/main/{ridge|cnn_lstm|ac_epmsm|nmf_ridge}.json`。Ridge和CNN-LSTM支持角度与速度，目标专用参数写入同文件的`target_options`；AC-EPMSM-Q与NMF-Ridge当前支持角度。

```powershell
# 检查默认六任务，不训练、不创建运行目录
python scripts/train_decoder.py --model ridge --check-data
python scripts/train_decoder.py --model cnn_lstm --target velocity --check-data
python scripts/train_decoder.py --model ac_epmsm --check-data
python scripts/train_decoder.py --model nmf_ridge --check-data
# 正式运行：每次创建独立运行目录
python scripts/train_decoder.py --model ridge
python scripts/train_decoder.py --model cnn_lstm
python scripts/train_decoder.py --model cnn_lstm --target velocity
python scripts/train_decoder.py --model ac_epmsm
python scripts/train_decoder.py --model nmf_ridge
# 专项实验使用完整独立配置
python scripts/train_decoder.py --config configs/motion_decoding/experiments/dropout/p04/cnn_lstm.json --check-data
python scripts/train_decoder.py --config configs/motion_decoding/experiments/dropout/p04/cnn_lstm.json
```

Ridge提取RMS/MAV/WL并回归；CNN-LSTM直接输入十通道带通波形；AC-EPMSM-Q采用肌肉作用先验与状态递推；NMF-Ridge采用全局加权字典、固定字典NNLS和独立的回归标准化。各模型参数沿用对应实现。

输入沿用`outputs/TUM/emg_preprocessed/v002_hu2018_with_rest/`及`outputs/TUM/reconstruction/tum_native/v002_anchored7/`。默认输出为`outputs/TUM/motion_decoding/main/<模型>/<angle或velocity>_YYYYMMDD_HHMMSS/`，专项输出为`outputs/TUM/motion_decoding/experiments/<因素>/<条件>/<模型>/<目标>_YYYYMMDD_HHMMSS/`。北京时间精确到秒，同秒重名追加编号；不覆盖已有运行。每次保留7个根文件和模型规定图表，三个种子在同一运行中保存。主配置、专项配置及运行元数据的规则见[配置指南](configs/运动解码配置指南.md)，方法与数据范围见[模型指导文档](docs/运动解码/TUM%2010通道四自由度运动解码模型指导文档.md)。

通道数量和肌肉去除实验分别放在`experiments/channel_count/`、`experiments/muscle_removal/`。CNN-LSTM已提供elbow、forearm_rotation和wrist三个四角度肌肉去除配置，通过可选的`channel_masking`在标准化后屏蔽指定通道，保持十通道网络和参数量；主配置缺省不屏蔽。实际减少输入通道数量的实验需另行适配模型维度。默认任务依据已有重复3成绩选择，后续结果按选定六任务的开发比较解释。

CNN-LSTM特征输入专项复用Ridge的十通道RMS/MAV/WL，每帧200 ms、步长10 ms，连续20帧覆盖390 ms历史，输出最后一帧末端的四角度。配置为`configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json`，输出至`outputs/TUM/motion_decoding/experiments/input_representation/features/cnn_lstm/angle_<北京时间>/`，每次独立运行、不覆盖。角度有效序列3601／3805／3761；与主配置200 ms波形模型比较时，按共同测试记录、时间、标签索引和数值对齐，比较同时包含输入表示与历史长度差异。

```powershell
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json --check-data
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json
```

390 ms波形历史专项使用`configs/motion_decoding/experiments/input_history/ms390/cnn_lstm.json`：完整十通道、780点输入、10 ms步长、四角度joint输出，不屏蔽肌肉，网络层规格和参数量与200 ms波形主配置相同。输出至`outputs/TUM/motion_decoding/experiments/input_history/ms390/cnn_lstm/angle_<北京时间>/`，每次独立运行。有效窗口3601／3805／3761，与390 ms特征专项的标签、时间和质量位完全对齐；两个表示的start_index定义不同，比较使用group、label_index和t。

```powershell
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_history/ms390/cnn_lstm.json --check-data
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_history/ms390/cnn_lstm.json
```

六特征CNN-LSTM专项位于`configs/motion_decoding/experiments/input_representation/features6/cnn_lstm.json`，按RMS、MAV、WL、DLD、RSM4、WAMP顺序提取每帧60维特征，输入`[B,6,10,20]`，同样覆盖390 ms并联合输出四角度。DLD epsilon固定1e-12 μV，RSM4使用原始二阶差分L2范数，WAMP阈值固定5 μV。输出至`outputs/TUM/motion_decoding/experiments/input_representation/features6/cnn_lstm/angle_<北京时间>/`，每次独立运行；与三特征专项的3601／3805／3761个窗口和标签一致。

```powershell
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_representation/features6/cnn_lstm.json --check-data
python scripts/train_decoder.py --model cnn_lstm --target angle --config configs/motion_decoding/experiments/input_representation/features6/cnn_lstm.json
```

关联肌肉跨自由度实验位于`configs/motion_decoding/experiments/muscle_transfer/`，包括肘、前臂、腕三组各自的exclusive／shared策略，以及肘与前臂肌肉并集预测两腕角。exclusive按完整分组交集剔除，共享肌肉为BICl、BICs、BRD；腕组两种策略等价。非保留通道标准化后置零，输出适配为2或3个角度，并使用完整四角有限标签维持与主配置相同的窗口。

预处理最终输入实验为`configs/motion_decoding/experiments/input_representation/preprocessed_normalized/cnn_lstm.json`，读取emg_normalized归一化包络，预测四角度，输入不追加Z-score。该包络沿用上游全运动任务峰值尺度，包含留出重复的肌电输入；协议与八组完整清单见[配置指南](configs/运动解码配置指南.md#关联肌肉跨自由度与归一化输入八组实验)。八组均沿用200 ms窗口、10 ms步长及默认六任务，输出位于对应专项条件的`cnn_lstm/angle_<北京时间>/`，不覆盖已有运行。

```powershell
python scripts/train_decoder.py --config configs/motion_decoding/experiments/muscle_transfer/elbow_forearm_to_wrist/cnn_lstm.json --check-data
python scripts/train_decoder.py --config configs/motion_decoding/experiments/muscle_transfer/elbow_forearm_to_wrist/cnn_lstm.json
python scripts/train_decoder.py --config configs/motion_decoding/experiments/input_representation/preprocessed_normalized/cnn_lstm.json --check-data
python scripts/train_decoder.py --config configs/motion_decoding/experiments/input_representation/preprocessed_normalized/cnn_lstm.json
```

对应肌肉预测单角度的四组配置位于`configs/motion_decoding/experiments/muscle_specific/{elbow_fe,forearm_rotation,wrist_fe,wrist_rd}/cnn_lstm.json`，分别保留完整肘、前臂或腕关联肌肉，预测其对应的一个角度。均使用200 ms带通波形、默认六任务和主配置的共同四角有限窗口，非保留通道标准化后置零。输出至`outputs/TUM/motion_decoding/experiments/muscle_specific/<条件>/cnn_lstm/angle_<北京时间>/`，独立运行、不覆盖；逐组说明见[配置指南](configs/运动解码配置指南.md#关联肌肉预测对应单角度四组实验)。

```powershell
python scripts/train_decoder.py --config configs/motion_decoding/experiments/muscle_specific/elbow_fe/cnn_lstm.json --check-data
python scripts/train_decoder.py --config configs/motion_decoding/experiments/muscle_specific/elbow_fe/cnn_lstm.json
```

## 可视化

可视化实现统一放在 `src/visualization/`：`emg/` 负责肌电查看，`emg_kinematics/` 负责肌电与运动同步查看，`reconstruction/` 负责新老方法的独立运动学查看，`comparison/` 负责方法对比。重建算法和比较统计仍位于 `src/motion_reconstruction/`。

四个日常入口统一位于 `scripts/visualize/`，读取现成结果，无须重建。统一重建查看入口已覆盖新方法，因此删除重复的 `visualize_tum_native.py` 快捷入口；原位置参数、`--frame` 和 `--save` 可在统一入口加 `--algorithm tum_native` 后使用。

新方法Tkinter查看器顶部可打开`reconstruction.npz`、选择结果根目录，或用受试者／试验下拉框和“上一条／下一条”切换记录；切换后同步刷新骨架、七角度和七角速度，不写回重建结果。

```powershell
# 老方法：标记点、骨架和角度
python scripts/visualize/visualize_reconstruction.py --algorithm legacy_g99
# 新方法：Tkinter界面，骨架＋七角度＋右侧七角速度
python scripts/visualize/visualize_reconstruction.py --algorithm tum_native --results outputs/TUM/reconstruction/tum_native/v002_anchored7/subj_001/trials/trial_043
# 新方法：仅读取上述结果，导出同一布局的静态图（覆盖指定图片，不写回重建）
python scripts/visualize/visualize_reconstruction.py --algorithm tum_native --results outputs/TUM/reconstruction/tum_native/v002_anchored7/subj_001/trials/trial_043 --preview outputs/TUM/_checks/native_angles_velocity.png --frame 2188
# 新老方法对照
python scripts/visualize/visualize_reconstruction_comparison.py --subject 1 --trial 43 --method ekf
# 肌电波形、包络、热图与频谱
python scripts/visualize/visualize_emg.py --data outputs/TUM/emg_preprocessed/v002_hu2018_with_rest/subj_001/trial_001/emg_preprocessed.npz
# 新方法v002运动与肌电同步查看（默认）
python scripts/visualize/visualize_emg_kinematics.py
# 切换老方法
python scripts/visualize/visualize_emg_kinematics.py --algorithm legacy_g99
```

肌电及同步查看器默认示例仍使用 `v001_hu2018/subj_001/trial_005`；可在界面切换版本和试验，或用 `--data` 指定。同步查看器默认使用v002，界面“运动重建”可切换新老方法；肌电版本独立选择。操作、静态导出、自检与帧号约定见[可视化使用说明](docs/可视化使用说明.md)。

## 分析工具与归档

解码评估统一报告四个自由度的Pearson相关系数，适用于Ridge／CNN-LSTM及角度／角速度。对照图每个子图显示RMSE、R²、Pearson r；测试汇总图并列显示三项指标。已有结果可运行`python scripts/analysis/refresh_decoder_evaluation.py --subject 2`原位刷新：复用冻结测试预测，仅为训练侧曲线调用已保存模型推理，不训练、不改写模型或预测，也不创建backup。加`--check-only`只核对，`--runs <运行目录> ...`选择具体运行；完整口径见[运动解码指导文档](<docs/运动解码/TUM 10通道四自由度运动解码模型指导文档.md>)。

`scripts/analysis/` 保存仍可复用的统计、转换、审计和报告入口；`scripts/archive/` 保存老方法单条试验修复工具，不作为日常处理入口。归档工具可能写入清单或正式结果，使用前须确认具体任务范围；本次整理未执行这些工具。

```powershell
# 仅读取已有结果；默认目标已存在时拒绝覆盖，重跑须另指定独立--output
python scripts/analysis/analyze_reconstruction_trends.py --help
python scripts/analysis/rank_reconstruction_consistency.py --help
# 老方法角度统计沿用重建入口的分析模式
python scripts/reconstruct_angles.py --angle-statistics
```

分析运行参数见[新方法运动重建](docs/新方法运动重建.md#v002趋势分析流程)，前臂审计见[老方法运动重建](docs/老方法运动重建.md#前臂旋转质量检查)。其他分析入口包括 `audit_pronation.py`、`screen_pronation.py`。

## 目录与结果管理

| 路径 | 用途 |
|---|---|
| `datasets/`、`references/` | 原始数据与文献，保持原样 |
| `scripts/` | 重建、肌电预处理与运动解码训练主要入口 |
| `scripts/visualize/` | 四个日常可视化入口 |
| `scripts/analysis/` | 可复用分析、统计、审计和报告工具 |
| `scripts/archive/` | 历史专项任务脚本 |
| `src/`、`configs/` | 算法实现与版本参数，重建方法分开管理 |
| `docs/` | 按主题持续维护的中文说明与核心结论 |
| `outputs/TUM/reconstruction/` | 老方法、新方法及独立比较结果 |
| `outputs/TUM/emg_preprocessed/` | 按方法版本保存的肌电结果 |
| `outputs/TUM/motion_decoding/` | 解码模型、预测、评价和诊断图，不保留备份或数据集缓存 |
| `outputs/TUM/analysis/` | 数据集层面的独立图表 |
| `outputs/TUM/_checks/` | 数据集层面的试跑与整理快照 |

各重建方法的分析、验证和备份保存在各方法结果目录内部。逐次运行报告、CSV和图片保存在 `outputs/`，`docs/` 维护稳定说明和核心结论。输出导航见[运动重建输出目录](outputs/TUM/reconstruction/README.md)。

## 中文文档导航

- [数据集说明](docs/数据集说明.md)：MHH/TUM结构、配对、标记与质量。
- [TUM试验任务对照](docs/TUM试验任务对照.md)：受试者、试验与动作查表。
- [老方法运动重建](docs/老方法运动重建.md)：12坐标模型、实现与前臂质量检查。
- [新方法运动重建](docs/新方法运动重建.md)：v002模型、质量、同步与运行说明。
- [数据选择与角度解码排名](docs/数据选择与角度解码排名.md)：新老方法一致性排名与CNN-LSTM全任务角度解码排名；整体趋势及流程见新方法文档，异常与选数建议见数据集文档。
- [肌电预处理](docs/肌电预处理.md)：版本、滤波、归一化、输出和训练边界。
- [可视化使用说明](docs/可视化使用说明.md)：四个查看器的操作与导出。
- [TUM十通道四自由度运动解码指导](<docs/运动解码/TUM 10通道四自由度运动解码模型指导文档.md>)：已确定的角度Ridge数据适配、200 ms／10 ms窗口、试验划分、训练与评价流程。
- [研究报告](docs/研究报告.md)：保留现有内容与文件名。

训练集制作前须确定逐角质量、时间对齐、覆盖时长和活动范围，按受试者／任务／重复冻结划分；归一化等拟合参数只使用训练或独立校准数据。跨方法高相关不能替代独立角度精度验证。
