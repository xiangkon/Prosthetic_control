"""CNN-LSTM two-fold/three-seed development, refit and angle/velocity evaluation."""
from datetime import datetime,timedelta,timezone
from importlib.metadata import version
from pathlib import Path
import os
import math
import platform
from time import perf_counter

import numpy as np
import torch

from src.motion_reconstruction.tum_native.schema import sha256,Q_NAMES
from src.motion_reconstruction.paths import PROJECT
from .data import load_trials
from .features import validate_feature_parameters
from .neural_inputs import validate_input_options
from .evaluation import target_labels,metric_rows,aggregate_rows,write_csv,save_figures
from .models.cnn_lstm import CNNLSTMAngle,IndependentCNNLSTM,validate_dropout,masked_channel_indices
from .decoding import decoding_mode,project_trials
from .neural_training import fit_network,cpu_state,predict_trials,neural_dataset
from .pipeline import write_json
from .cohort_comparison import selected_plot_trials,compare_reference

METRICS=('rmse_deg','mae_deg','bias_deg','r2','pearson')


def validate_neural_config(config):
    validate_input_options(config)
    representation=config.get('input_representation','waveform')
    if representation not in ('waveform','feature_sequence'):raise ValueError('Unsupported CNN-LSTM input representation')
    if config['model']!='cnn_lstm' or config['target'] not in ('angle','velocity'):
        raise ValueError('CNN-LSTM requires a supported angle or velocity configuration')
    if representation=='waveform' and ('features' in config or 'feature_parameters' in config):raise ValueError('Waveform CNN-LSTM does not use feature vectors')
    if representation=='feature_sequence':
        if (config['target']!='angle' or decoding_mode(config)!='joint' or config.get('features') not in (['RMS','MAV','WL'],['RMS','MAV','WL','DLD','RSM4','WAMP'])
                or type(config.get('sequence_length')) is not int
                or config['sequence_length']<4):
            raise ValueError('Feature CNN-LSTM requires joint angles, three or six ordered features and >=4 frames')
        parameters=validate_feature_parameters(config['features'],config.get('feature_parameters'))
        if parameters or 'feature_parameters' in config:config['feature_parameters']=parameters
    if config['target']=='velocity' and config.get('comparison_run'):
        raise ValueError('Historical angle cohort comparison cannot be used for velocity')
    masked_channel_indices(config)
    allowed_windows=(200.,) if representation=='feature_sequence' else (200.,390.)
    if (config['sample_rate_hz']!=2000. or config['step_ms']!=10. or config['window_ms'] not in allowed_windows):
        raise ValueError('Expected 2000 Hz, 10 ms step; 200 ms features or 200/390 ms waveforms')
    dropout=validate_dropout(config.get('network',{}).get('dropout'))
    expected=dict(conv_filters=32,kernel_time=12,lstm_layers=3,lstm_hidden=64,fc_hidden=32,dropout=dropout)
    if config.get('network')!=expected:raise ValueError('Network differs from confirmed architecture')
    t=config['training']
    if (t['seeds']!=[42,2026,3407] or t['representative_seed']!=42 or t['num_workers']!=0
            or t['precision']!='float32' or t['batch_size']!=128 or t['max_epochs']!=100
            or t['patience']!=20 or t['min_delta']!=1e-5 or t['learning_rate']!=.000148
            or t['weight_decay']!=0. or t['gradient_clip']!=1.):
        raise ValueError('Training settings differ from the confirmed protocol')


def aggregate_seeds(by_seed,targets,target='angle'):
    first=next(iter(by_seed.values()))
    mean={};std={}
    metrics=tuple(m.replace('_deg','_deg_s') for m in METRICS) if target=='velocity' else METRICS
    for method in ('cnn_lstm','zero_baseline' if target=='velocity' else 'mean_baseline'):
        mean[method]={};std[method]={}
        for name in targets:
            mean[method][name]=dict(first[method][name]);std[method][name]={}
            for metric in metrics:
                values=[s[method][name][metric] for s in by_seed.values() if s[method][name][metric] is not None]
                mean[method][name][metric]=float(np.mean(values)) if values else None
                std[method][name][metric]=float(np.std(values,ddof=1)) if len(values)>1 else None
    return mean,std


def load_models(path,device='cpu'):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    target={'tum-cnn-lstm-angle-v1':'angle','tum-cnn-lstm-velocity-v1':'velocity'}.get(payload.get('schema'))
    unit_key,unit=('velocity_unit','rad/s') if target=='velocity' else ('angle_unit','rad')
    if target is None or payload.get(unit_key)!=unit or payload.get('target',target)!=target:
        raise ValueError('Unsupported neural decoder bundle')
    models={}
    dropout=payload.get('config',{}).get('network',{}).get('dropout',.2)
    masked=masked_channel_indices(payload.get('config',{}))
    representation=payload.get('config',{}).get('input_representation','waveform')
    decoder=CNNLSTMAngle
    saved_config=payload.get('config',{})
    window_samples=int(round(saved_config.get('sample_rate_hz',2000.)*saved_config.get('window_ms',200.)/1000))
    options={'masked_indices':masked,'window_samples':window_samples}
    if representation=='feature_sequence':
        from .models.feature_cnn_lstm import FeatureCNNLSTMAngle
        decoder=FeatureCNNLSTMAngle
        options={'sequence_length':payload['config']['sequence_length'],'masked_indices':masked}
    elif representation!='waveform':raise ValueError('Unsupported saved input representation')
    mode=payload.get('decoding_mode',payload.get('config',{}).get('decoding_mode','joint'))
    if mode not in ('joint','independent'):raise ValueError('Invalid saved decoding mode')
    for seed in payload['seeds']:
        state=payload['state_dicts'][str(seed)]
        if mode=='independent':
            parts=[]
            for index in range(len(payload['label_names'])):
                prefix=f'models.{index}.'
                values={key[len(prefix):]:value for key,value in state.items() if key.startswith(prefix)}
                parts.append(decoder(values['x_mean'],values['x_scale'],values['y_mean'],values['y_scale'],dropout=dropout,**options))
            model=IndependentCNNLSTM(parts)
        else:model=decoder(state['x_mean'],state['x_scale'],state['y_mean'],state['y_scale'],dropout=dropout,**options)
        model.load_state_dict(state,strict=True);model.to(device).eval();models[seed]=model
    return models,payload


def write_report(config,output,manifest,mean,std,by_seed):
    mode=decoding_mode(config)
    count=len(config['targets'])
    labels=target_labels(config['targets'])
    velocity=config.get('target','angle')=='velocity'
    quantity,unit,internal_unit=('角速度','°/s','rad/s') if velocity else ('角度','°','rad')
    metric_suffix='deg_s' if velocity else 'deg'
    rmse_key,mae_key=f'rmse_{metric_suffix}',f'mae_{metric_suffix}'
    baseline_method,baseline_label=('zero_baseline','零速度') if velocity else ('mean_baseline','训练均值')
    run=manifest.get('run')
    final_dir=Path(run['output_dir']) if run else output
    lines=[f'# TUM {count}自由度{quantity}CNN-LSTM训练与评估','',
        *([f'运行开始：{run["started_at"]}；运行编号：`{run["run_id"]}`。',
           f'输出目录：`{run["output_dir"]}`。',''] if run else []),
        f'受试者{config.get("subject",2):03d}，{len(config["cohort"])}类动作：'+
        '、'.join(str(r['task']) for r in config['cohort'])+f'。输入十通道带通波形，200 ms窗口、10 ms步长；{count}自由度{quantity}标签，预测文件单位{internal_unit}，图表和误差单位{unit}。',
        f'解码模式：{mode}。'+('每个自由度使用完整独立网络、目标缩放和验证轮数，不共享CNN、LSTM或输出层参数；共用试验与窗口。' if mode=='independent' else '一个网络联合输出所有选定自由度。'),
        f'两层时间CNN → 三层64单元单向LSTM → Dropout({config.get("network",{}).get("dropout",.2):g}) → FC32 → FC{1 if mode=="independent" else count} → 逆标准化。',
        f'参数量：{manifest["parameters"]:,}。pt环境，设备：{manifest["software"]["device"]}。','',
        '## 数据与训练','',
        f'重复1和2互换训练／验证，各折独立拟合输入及目标缩放；每条试验训练总权重相同。肌电窗口通过edge_valid，保留所有有限{quantity}标签，relative_valid仅用于质量追溯。',
        '输入标准化统计有效窗口覆盖的原始采样点并集，每点计一次；窗口在内存中按索引切片。',
        f'窗口数：重复1={manifest["counts"]["train"]}，重复2={manifest["counts"]["validation"]}，测试重复3={manifest["counts"]["test"]}。',
        'Adam学习率1.48e-4，batch 128，梯度裁剪1.0。验证监控逐试验／逐角等权标准化RMSE，min_delta=1e-5，patience=20，最多100 epoch。',
        f'最终轮数：**{manifest["final_epochs"]}**。'+('各自由度分别取自己的六个最佳epoch中位数向上取整。' if mode=='independent' else '取六个最佳epoch中位数向上取整。')+'合并重复1＋2，各种子重新初始化并固定轮数训练。','',
        '| 目标 | 种子 | 方向 | 最佳epoch | 停止epoch | 最佳验证标准化RMSE |','|---|---:|---|---:|---:|---:|']
    for row in manifest['cross_validation']:
        lines.append(f'|{row.get("decoder_target","joint")}|{row["seed"]}|{row["fold"]}|{row["best_epoch"]}|{row["stop_epoch"]}|{row["best_validation_standardized_rmse"]:.5f}|')
    if velocity:
        lines+=['','### 角速度标签', '',
            '直接从500 Hz原生角度的连续有限片段，用51点、三阶SG居中求导；各端排除25点（50 ms），不跨NaN或时钟缺口。按原脉冲映射同步到肌电时钟，并除以clock_scale换算变化率；不对2000 Hz插值角度求导。',
            '模型独立初始化和训练；输入不包含真实角度或真实角速度。固定使用零速度基线，不积分或改写角度预测。']
    if config.get('cohort_selection'):
        selection=config['cohort_selection']
        trial_counts=manifest.get('trial_counts',{s:sum(r.get(s) is not None for r in config['cohort']) for s in ('train','validation','test')})
        lines+=['','### 动作与有效配对记录','',
            f'动作来源：{selection.get("description", "前臂旋转＋桡尺偏趋势一致性排名")}；选取前{selection["top_k"]}名后使用受试者{config["subject"]:03d}的有效配对记录。',
            '重复编号沿用重建报告job.repeat，即官方Kinematics有效列表中的位置；肌电按相同trial编号配对。',
            f'实际开发记录{trial_counts["train"]}+{trial_counts["validation"]}条，测试{trial_counts["test"]}条。缺失记录列为空，保留所选{selection["top_k"]}类动作的可用配对。','',
            '| 排名 | Task | 重复1 trial | 重复2 trial | 重复3 trial |','|---:|---:|---:|---:|---:|']
        order=selection['task_order']
        for task in order:
            r=next(r for r in config['cohort'] if r['task']==task)
            lines.append('|'+ '|'.join([str(order.index(task)+1),str(task),*[f'{r[s]:03d}' if r.get(s) is not None else '缺失' for s in ('train','validation','test')]])+'|')
        unavailable=selection.get('unavailable_records',[])
        if unavailable:
            lines+=['','缺失记录：'+'；'.join(f'Task {r["task"]}重复{r["repeat"]}：{r["problem"]}' for r in unavailable)+'。']
        if config.get('comparison_run'):
            lines+=['','原六动作曲线保持同一测试记录，其余测试动作全部纳入指标表及总体汇总。']
    if config.get('channel_masking'):
        removed=config['channel_masking']['channels']
        lines+=['','### 肌肉通道信息去除','',
            '屏蔽通道：'+ '、'.join(removed)+f'。其余{10-len(removed)}路保留肌电信息，输入仍为十路。',
            '训练、验证、测试及重载推理均在训练尺度标准化后将指定通道置零。网络结构及参数量与完整输入一致；窗口与标签筛选继续使用完整十通道规则。']
    lines+=['', '## 测试结果','',
        '先逐测试试验／自由度计算指标，再按动作等权；下表为三个随机种子的均值±样本标准差。',
        f'| 自由度 | RMSE（{unit}） | {baseline_label}基线RMSE（{unit}） | MAE（{unit}） | R² | Pearson |','|---|---:|---:|---:|---:|---:|']
    def pair(name,metric):
        m,s=mean['cnn_lstm'][name][metric],std['cnn_lstm'][name][metric]
        return '不可定义' if m is None else f'{m:.4f} ± {s:.4f}' if s is not None else f'{m:.4f}'
    for label,name in zip(labels,config['targets']):
        lines.append('|'+ '|'.join([label,pair(name,rmse_key),f'{mean[baseline_method][name][rmse_key]:.4f}',
                                   pair(name,mae_key),pair(name,'r2'),pair(name,'pearson')])+'|')
    lines+=['','### 各种子总体表现','',
        f'| 种子 | {count}自由度平均RMSE（{unit}） | {count}自由度平均R² |','|---:|---:|---:|']
    for seed,s in by_seed.items():
        rmse=np.mean([s['cnn_lstm'][n][rmse_key] for n in config['targets']])
        defined=[s['cnn_lstm'][n]['r2'] for n in config['targets'] if s['cnn_lstm'][n]['r2'] is not None]
        r2=f'{np.mean(defined):.4f}' if defined else '不可定义'
        lines.append(f'|{seed}|{rmse:.4f}|{r2}|')
    comparison=manifest.get('matched_comparison')
    if comparison:
        lines+=['','### 原六动作相同测试记录上的对照','',
            f'固定Task '+ '、'.join(map(str,comparison['tasks']))+
            f'，共{comparison["windows"]}个相同测试窗口；标签、时间和样本索引已逐点核对。下表均为三个种子的平均指标。','',
            '| 自由度 | 原六动作模型RMSE（°） | 本次模型RMSE（°） | 原R² | 本次R² |','|---|---:|---:|---:|---:|']
        for label,name in zip(labels,config['targets']):
            old=comparison['reference_mean']['cnn_lstm'][name];new=comparison['mean']['cnn_lstm'][name]
            lines.append(f'|{label}|{old["rmse_deg"]:.4f}|{new["rmse_deg"]:.4f}|{old["r2"]:.4f}|{new["r2"]:.4f}|')
        lines+=['',f'原六动作模型平均RMSE {comparison["reference_mean_rmse_deg"]:.4f}°，本次模型在同一测试集合上为{comparison["mean_rmse_deg"]:.4f}°；'+
                f'改善率（原−新）/原为 **{comparison["improvement_percent"]:+.2f}%**。',
                '总体测试结果覆盖扩展后的动作集合；以上配对结果用于观察增加训练数据对原六动作的影响。']
    lines+=['','## 曲线与产物','',
        '对照和残差固定展示种子42，左列重复1拟合内效果、右列重复3测试；每个对照子图标注RMSE、R²和Pearson r。指标汇总图显示三种子均值±样本标准差。',
        '[测试汇总图](figures/test_summary.png)','']
    for row in config['cohort']:
        if row['task'] not in config.get('visualization_tasks',[r['task'] for r in config['cohort']]):continue
        trial=row['test']
        lines.append(f'- Task {row["task"]}：[{quantity}对照](figures/trial_{trial:03d}_{"velocity" if velocity else "angles"}.png)／[残差](figures/trial_{trial:03d}_residuals.png)。')
    prefix,suffix=('dq','rad_s') if velocity else ('q','rad')
    lines+=['',f'- [model.pt](model.pt)：三个最终种子的state_dict、通道／目标顺序、结构与缩放参数；调用load_models后输入[B,1,10,400]原始带通波形，模型返回{internal_unit}。',
        '- [validation_search.csv](validation_search.csv)：两折三种子的逐epoch记录及最终训练历史。',
        '- [test_metrics.csv](test_metrics.csv)：各种子逐试验／自由度结果与共同基线。',
        '- [metrics_summary.json](metrics_summary.json)：逐种子和均值／标准差汇总。',
        f'- [test_predictions.npz](test_predictions.npz)：{prefix}_reference_{suffix}[N,{count}]、{prefix}_prediction_{suffix}[3,N,{count}]、seeds及样本索引和质量标记。输出顺序与配置targets一致。',
        '- [manifest.json](manifest.json)：来源哈希、环境、折、种子、epoch、时间及文件核验。','',
        '## 结果解读','',
        f'本轮评价同一受试者已见动作的跨重复{quantity}恢复。参考标签来自v002重建角度'+('的SG导数' if velocity else '')+'；输入采用离线零相位滤波。'+('角速度为模型坐标变化率。' if velocity else '重复3已有其他模型的开发评价记录。'),
        ('原六动作模型对照采用上述相同测试记录的配对指标。' if comparison else f'各自由度同时报告{baseline_label}基线。'),
        f'总耗时：{manifest["timing"]["total_s"]:.1f} s。单窗口推理中位数：{manifest["timing"]["single_window_inference_ms"]:.3f} ms（包括模型内缩放，不含滤波和窗口等待）。','']
    if config.get('input_representation')=='feature_sequence':
        length=config['sequence_length'];history=config['window_ms']+(length-1)*config['step_ms']
        count=len(config['features']);names='/'.join(config['features'])
        ordering='、'.join(f'{name}十通道' for name in config['features'])
        lines=[line.replace('输入十通道带通波形，200 ms窗口、10 ms步长',f'输入十通道{names}，200 ms特征窗口、10 ms帧步长、{length}帧序列')
            .replace('输入标准化统计有效窗口覆盖的原始采样点并集，每点计一次；窗口在内存中按索引切片。',
                     f'输入标准化只统计训练序列覆盖的特征帧并集，每帧计一次；特征按{ordering}排列。')
            .replace('输入[B,1,10,400]原始带通波形',f'输入[B,{count},10,{length}]原始{names}特征') for line in lines]
        lines+=['','## 特征输入与比较范围','',
            f'每帧复用Ridge特征实现，特征为{names}，连续{length}帧覆盖{history:g} ms原始肌电历史，预测最后一帧末端。',
            f'{count}类特征为{count}个输入特征图，十块肌肉为通道轴，帧为时间轴；两次时间池化后输入LSTM。第一层卷积输入从1改为{count}，其余卷积、LSTM和输出层规格沿用波形模型，实际参数量见manifest。',
            '历史只要求输入有效，中间标签缺失不影响最后一帧的有限标签；不跨试验、输入无效段或时钟缺口构序列。',
            '测试指标覆盖本模型的有效序列。跨模型比较按group、label_index及t对齐共同测试样本并核对标签，同时记录历史长度、特征数和参数量。',
            '推理计时仅含已提取特征的模型内标准化及网络，不含特征提取；端到端耗时比较另计特征提取成本。','']
        if config.get('feature_parameters'):
            lines+=['特征参数：`'+str(config['feature_parameters'])+'`。DLD epsilon和WAMP阈值单位均为μV；RSM4的None表示原始二阶差分L2范数。','']
    elif config['window_ms']!=200.:
        window=int(round(config['sample_rate_hz']*config['window_ms']/1000))
        lines=[line.replace('200 ms窗口',f'{config["window_ms"]:g} ms窗口')
                   .replace('输入[B,1,10,400]',f'输入[B,1,10,{window}]') for line in lines]
        lines+=['','## 波形历史长度专项','',
            f'输入为十通道{window}点带通肌电，历史覆盖{config["window_ms"]:g} ms，10 ms步长，预测窗口末端。',
            f'两次时间池化后LSTM处理{window//4}步；卷积、LSTM层数、隐藏维度和参数量与200 ms波形模型一致。',
            '与390 ms特征序列模型比较时核对共同的group、label_index、t和参考标签；start_index分别表示波形窗口起点和最后一帧特征窗口起点，不作为跨表示相等条件。','']
    if config.get('window_validity_targets'):
        lines+=['','## 共同窗口与输出子集','',
            '窗口有效性使用'+ '、'.join(config['window_validity_targets'])+'的共同有限标签；仅以配置targets中的角度监督模型。',
            '与四输出主配置比较时，按group、label_index、t核对共同样本，并取主模型的对应输出列。','']
    if config.get('experiment',{}).get('factor')=='muscle_transfer':
        lines+=['','## 关联肌肉跨自由度输入','',
            '保留输入信息：'+ '、'.join(config['experiment']['retained_channels'])+'；输出：'+ '、'.join(config['targets'])+'。',
            '非保留通道在标准化后置零，输入仍为十通道；卷积与LSTM规格沿用主配置，输出层按目标数适配。']
        if config['experiment'].get('equivalent_condition'):
            lines+=['该条件与'+config['experiment']['equivalent_condition']+'的保留通道和预测目标相同，属于重复条件。']
    if config.get('emg_signal')=='emg_normalized':
        lines=[line.replace('输入十通道带通波形','输入十通道预处理归一化包络')
            .replace('各折独立拟合输入及目标缩放','各折独立拟合目标缩放，输入直接使用上游归一化包络')
            .replace('输入标准化统计有效窗口覆盖的原始采样点并集，每点计一次；窗口在内存中按索引切片。',
                     '输入不再执行Z-score，模型输入均值固定0、尺度固定1；目标仍使用训练部分均值和标准差。')
            .replace('原始带通波形','预处理归一化包络') for line in lines]
        lines+=['','## 预处理最终归一化输入','',
            '直接读取emg_preprocessed.npz的emg_normalized：带通后整流、低通，再除以该受试者逐通道运动包络峰值，单位为无量纲。',
            '沿用上游subject_channel_max_over_motion_tasks_1_30尺度，包含留出重复的肌电输入；本条件评价该既有预处理产物，不重新估计输入尺度，也不追加Z-score。',
            '每条试验的归一化范围、分母和任务编号记录在manifest的trial_metadata中。','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def train_and_evaluate(config,output,tracker,run=None):
    validate_neural_config(config)
    target=config['target']
    mode=decoding_mode(config)
    velocity=target=='velocity'
    prefix,suffix,unit_key,unit=('dq','rad_s','velocity_unit','rad/s') if velocity else ('q','rad','angle_unit','rad')
    output=Path(output);settings=config['training'];started=perf_counter()
    masked=masked_channel_indices(config)
    masking_options={'masked_indices':masked} if masked else {}
    representation=config.get('input_representation','waveform')
    if representation=='feature_sequence':masking_options.update(input_representation=representation,sequence_length=config['sequence_length'])
    window_samples=int(round(config['sample_rate_hz']*config['window_ms']/1000))
    if representation=='waveform' and window_samples!=400:masking_options['window_samples']=window_samples
    if config.get('waveform_input_standardization','training_zscore')!='training_zscore':
        masking_options['waveform_input_standardization']=config['waveform_input_standardization']
    if config.get('cohort_selection'):
        selection=config['cohort_selection']
        if selection.get('ranking_source'):
            actual=tracker.register(PROJECT/selection['ranking_source'])
            if actual!=selection['ranking_sha256']:raise ValueError('Ranking source changed after cohort selection')
        tracker.register(PROJECT/f'datasets/TUM/TUM/subj_{config["subject"]:03d}/trial_info.mat')
    if config.get('comparison_run'):
        for path in sorted((PROJECT/config['comparison_run']).rglob('*')):
            if path.is_file():tracker.register(path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1)
    fitting=load_trials(config,['train','validation'],tracker,representation=representation)
    train=[t for t in fitting if t.split=='train'];validation=[t for t in fitting if t.split=='validation']
    history=[];cv=[]
    groups=[(name,[j]) for j,name in enumerate(config['targets'])] if mode=='independent' else [('joint',None)]
    for name,columns in groups:
        a,b=(project_trials(train,columns),project_trials(validation,columns)) if columns is not None else (train,validation)
        print(f'Cross-validation: {name}',flush=True)
        for seed in settings['seeds']:
            for fold,first,second in [('repeat1_to_repeat2',a,b),('repeat2_to_repeat1',b,a)]:
                model,rows,info,_=fit_network(first,second,settings,seed,device,fold,target=target,dropout=config['network']['dropout'],**masking_options)
                if mode=='independent':
                    info['decoder_target']=name
                    rows=[dict(decoder_target=name,**r) for r in rows]
                cv.append(info);history.extend(rows);del model
    epochs={name:int(np.clip(math.ceil(np.median([r['best_epoch'] for r in cv if r.get('decoder_target','joint')==name])),1,settings['max_epochs'])) for name,_ in groups}
    final_epochs=epochs if mode=='independent' else epochs['joint']
    print(f'CV finished; final_epochs={final_epochs}; test remains unloaded',flush=True)
    states={};final_info=[];baseline=None
    for seed in settings['seeds']:
        parts=[];baselines=[]
        for name,columns in groups:
            samples=project_trials(fitting,columns) if columns is not None else fitting
            model,rows,info,base=fit_network(samples,[],settings,seed,device,'combined_repeat1_2',fixed_epochs=epochs[name],target=target,dropout=config['network']['dropout'],**masking_options)
            if mode=='independent':
                info['decoder_target']=name
                rows=[dict(decoder_target=name,**r) for r in rows]
            history.extend(rows);final_info.append(info);parts.append(model);baselines.append(base)
        model=IndependentCNNLSTM(parts).to(device).eval() if mode=='independent' else parts[0]
        baseline=np.concatenate(baselines)
        states[str(seed)]=cpu_state(model)
        del model
    bundle=dict(schema=f'tum-cnn-lstm-{target}-v1',target=target,decoding_mode=mode,run=run,config=config,seeds=settings['seeds'],
                channel_names=[c['name'] for c in config['channels']],label_names=config['targets'],
                state_dicts=states,final_epochs=final_epochs)
    bundle.update({unit_key:unit,f'baseline_{suffix}':torch.tensor(baseline,dtype=torch.float64)})
    torch.save(bundle,output/'model.pt')
    models,reloaded=load_models(output/'model.pt',device)
    for seed,model in models.items():
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(),states[str(seed)][key],rtol=0,atol=0)
    workflow=['loaded_development_only','completed_cv_for_all_decoders','determined_final_epochs_without_test',
              'refit_all_seeds_and_decoders','saved_and_reloaded_all_models_before_test']
    test=load_trials(config,['test'],tracker,representation=representation)
    if {t.key for t in fitting}&{t.key for t in test}:raise ValueError('Test leakage')
    workflow.append('loaded_test_after_all_models_frozen')
    by_seed={};predictions={};csv_rows=[]
    for seed,model in models.items():
        pred=predict_trials(model,test,settings['batch_size'],device);predictions[seed]=pred
        rows=metric_rows(test,pred,baseline,config['targets'],target,method='cnn_lstm')
        by_seed[str(seed)]=aggregate_rows(rows,config['targets'],target,method='cnn_lstm')
        csv_rows.extend(dict(seed=seed,**r) for r in rows if r['method']=='cnn_lstm')
    csv_rows.extend(dict(seed='',**r) for r in rows if r['method']==('zero_baseline' if velocity else 'mean_baseline'))
    write_csv(output/'test_metrics.csv',csv_rows);write_csv(output/'validation_search.csv',history)
    mean,std=aggregate_seeds(by_seed,config['targets'],target)
    comparison=compare_reference(config,test,csv_rows,aggregate_seeds) if config.get('comparison_run') else None
    write_json(output/'metrics_summary.json',dict(aggregation='trial within task, equal tasks; three seeds sample std ddof=1',
        seeds=settings['seeds'],decoding_mode=mode,by_seed=by_seed,mean=mean,std=std,representative_seed=42,matched_comparison=comparison))
    payload={f'{prefix}_reference_{suffix}':np.concatenate([t.y for t in test]),
        f'{prefix}_prediction_{suffix}':np.stack([np.concatenate([predictions[s][t.key] for t in test]) for s in settings['seeds']]),
        f'{prefix}_baseline_{suffix}':np.broadcast_to(baseline,(sum(len(t.y) for t in test),len(config['targets']))),unit_key:np.array(unit)}
    np.savez_compressed(output/'test_predictions.npz',**payload,seeds=np.array(settings['seeds']),
        group=np.concatenate([t.groups for t in test]),t=np.concatenate([t.time for t in test]),
        start_index=np.concatenate([t.start_indices for t in test]),label_index=np.concatenate([t.label_indices for t in test]),
        flags=np.concatenate([t.flags for t in test]),relative_valid=np.concatenate([t.relative_valid for t in test]),
        label_names=np.array(config['targets']),target=np.array(target),decoding_mode=np.array(mode))
    representative=models[42];paired=dict(predictions[42])
    plot_train,plot_test=selected_plot_trials(config,train,test)
    paired.update(predict_trials(representative,plot_train,settings['batch_size'],device))
    save_figures(output/'figures',plot_test,paired,baseline,mean,config['targets'],config['step_ms']/1000,plot_train,
                 target=target,method='cnn_lstm',prediction_label='CNN-LSTM',summary_std=std,
                 figure_note=f'曲线seed42；汇总{len(test)}动作3种子均值±标准差',summary_task_count=len(test))
    if representation=='feature_sequence':
        example=neural_dataset(train,representation)[0][0].unsqueeze(0).to(device)
    else:
        example=torch.from_numpy(train[0].signal[train[0].start_indices[0]:train[0].start_indices[0]+window_samples].T.copy()).view(1,1,10,window_samples).to(device)
    representative.eval()
    with torch.inference_mode():
        for _ in range(10):representative(example)
        times=[]
        for _ in range(100):
            if device.type=='cuda':torch.cuda.synchronize()
            tick=perf_counter();representative(example)
            if device.type=='cuda':torch.cuda.synchronize()
            times.append((perf_counter()-tick)*1000)
    tracker.verify();workflow.append('sources_and_protected_results_verified')
    all_trials=fitting+test
    counts={s:sum(len(t.y) for t in all_trials if t.split==s) for s in ('train','validation','test')}
    manifest=dict(status='complete',run=run,finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),config=config,
        counts=counts,matches_reference_counts=counts==config['reference_window_counts'] if 'reference_window_counts' in config else None,
        trial_counts={s:sum(t.split==s for t in all_trials) for s in ('train','validation','test')},
        matched_comparison=comparison,visualization_tasks=config.get('visualization_tasks',[t.task for t in test]),
        parameters=sum(p.numel() for p in representative.parameters()),decoding_mode=mode,cross_validation=cv,final_epochs=final_epochs,
        final_training=final_info,workflow=workflow,trial_metadata=[t.metadata for t in all_trials],
        source_files=tracker.files,source_files_unchanged=True,
        motion_quality_used_for_filtering=False,test_used_for_model_selection=False,
        retained_windows_with_any_relative_invalid={s:sum(int((~t.relative_valid.all(1)).sum()) for t in all_trials if t.split==s)
                                                   for s in ('train','validation','test')},
        software=dict(conda_environment='pt',python=platform.python_version(),torch=str(torch.__version__),
                      numpy=np.__version__,scipy=version('scipy'),matplotlib=version('matplotlib'),cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',
                      deterministic_algorithms=True,cublas_workspace=':4096:8',tf32=False,precision='float32'),
        timing=dict(total_s=perf_counter()-started,single_window_inference_ms=float(np.median(times))))
    if manifest['matches_reference_counts'] is False:raise ValueError(f'Unexpected {target} window counts')
    write_report(config,output,manifest,mean,std,by_seed)
    manifest['outputs']={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output/'manifest.json',manifest)
    return dict(counts=counts,final_epochs=final_epochs,test_mean=mean['cnn_lstm'],test_std=std['cnn_lstm'])
