"""Bidirectional repeat-level Ridge CV, refit, then held-out evaluation."""
import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy

from src.motion_reconstruction.paths import PROJECT
from src.motion_reconstruction.tum_native.schema import sha256
from .data import SourceTracker, load_trials, project_path, stacked, validate_config
from .evaluation import target_labels, aggregate_rows, metric_rows, save_figures, validation_score, write_csv
from .decoding import decoding_mode,project_trials
from .cohort_comparison import selected_plot_trials
from .features import DEFAULT_FEATURES,SUPPORTED_FEATURES, feature_names,feature_channel_indices
from .models.ridge import RidgeDecoder
from .runs import new_run
from .configuration import load_config, output_root as resolve_output_root

DEFAULT_CONFIG = PROJECT/'configs/motion_decoding/main/ridge.json'


def write_json(path, values):
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def select_model(train, validation, lambdas, target='angle'):
    if {t.key for t in train} & {t.key for t in validation}:
        raise ValueError('Trial leakage between training and validation')
    rows = []
    for value in lambdas:
        start = perf_counter()
        scores, angle_scores, details = [], [], {}
        for label, fitting, held_out in [('repeat1_to_repeat2',train,validation),('repeat2_to_repeat1',validation,train)]:
            x, y, groups = stacked(fitting)
            model = RidgeDecoder.fit(x,y,groups,value,target)
            score, angles = validation_score(held_out,model)
            scores.append(score); angle_scores.append(angles)
            details[label+'_standardized_rmse'] = score
            details.update({f'{label}_target_{j}_standardized_rmse':v for j,v in enumerate(angles)})
        rows.append(dict(regularization=float(value), validation_macro_standardized_rmse=float(np.mean(scores)),
                         fit_seconds=perf_counter()-start, **details,
                         **{f'target_{j}_standardized_rmse':float(v) for j,v in enumerate(np.mean(angle_scores,axis=0))}))
    # Deterministic tie rule: prefer stronger regularization for an exactly equal score.
    selected = min(rows, key=lambda row:(row['validation_macro_standardized_rmse'], -row['regularization']))
    return selected['regularization'], rows


def report_markdown(config, counts, selected, metrics, timing, summary, trials):
    velocity = config['target']=='velocity'
    quantity, unit = ('角速度','°/s') if velocity else ('角度','°')
    suffix = '_deg_s' if velocity else '_deg'
    baseline = 'zero_baseline' if velocity else 'mean_baseline'
    baseline_label = '零速度基线' if velocity else '均值基线'
    curve_kind = 'velocity' if velocity else 'angles'
    run=summary.get('run')
    mode=decoding_mode(config)
    selection_text='；'.join(f'{name}={value:g}' for name,value in selected.items()) if isinstance(selected,dict) else f'{selected:g}'
    lines=[f'# TUM {len(config["targets"])}自由度{quantity}Ridge：训练与测试报告','',
        *([f'运行开始：{run["started_at"]}；运行编号：`{run["run_id"]}`。',
           f'输出目录：`{run["output_dir"]}`。',''] if run else []),
        f'受试者：{config["subject"]:03d}；Task：'+', '.join(str(r['task']) for r in config['cohort'])+'。',
        f'{config["window_ms"]:g} ms窗口、{config["step_ms"]:g} ms步长；'
        f'{len(feature_channel_indices(config))*len(config.get("features", DEFAULT_FEATURES))}维'
        f'{"/".join(config.get("features", DEFAULT_FEATURES))}特征；选择的λ：{selection_text}。',
        f'解码模式：{mode}。'+('各自由度独立双向验证选择λ、独立拟合目标标准化和回归系数；共用试验与输入窗口。' if mode=='independent' else '联合输出，共用一个验证选择的λ。'),
        '肌电完整窗口通过edge_valid；选定目标均有限，不按relative_valid或运动学质量位剔除。',
        '质量标记保留；结果评价对象是v002重建参考标签，并非独立测量真值。','',
        '## 数据划分','', '|集合|试验数|窗口数|','|---|---:|---:|']
    for split,title in [('train','训练：重复1'),('validation','验证：重复2'),('test','测试：重复3')]:
        lines.append(f'|{title}|{sum(t.split==split for t in trials)}|{counts[split]}|')
    if 'feature_channels' in config:
        lines += ['', '肌肉通道特征选择：仅使用'+ '、'.join(config['feature_channels'])+'的全部所选特征；其余通道不进入回归。完整十通道仍参与窗口有效性检查，四角度输出及双向验证选参规则保持不变。']
    if config.get('feature_parameters'):
        lines+=['', '特征参数（幅值单位与输入一致，本项目为µV）：`'+json.dumps(config['feature_parameters'],ensure_ascii=False,sort_keys=True)+'`。DLD采用epsilon下限；RSM4的power_lambda为空表示原始二阶差分L2范数；WAMP严格计数绝对差值大于threshold。']
    lines += ['', '重复1训练→重复2验证、重复2训练→重复1验证；两个方向及各试验等权'+('分别为每个自由度选择λ' if mode=='independent' else '选择所有输出共用的λ')+'；每折独立拟合标准化。随后合并重复1＋2重拟合；最终模型保存后才加载测试记录。',
        '各试验训练总权重相同。主评价先逐试验计算，再按动作与试验等权，不将重叠窗口视为独立试验。','',
        '## 封存测试结果','',
        f'|自由度|Ridge RMSE/{unit}|{baseline_label}RMSE/{unit}|Ridge MAE/{unit}|Ridge R²|Ridge Pearson|Ridge偏差/{unit}|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def fmt(value): return '不可定义' if value is None else f'{value:.4f}'
    for label,name in zip(target_labels(config['targets']),config['targets']):
        r,b=metrics['ridge'][name],metrics[baseline][name]
        lines.append('|'+ '|'.join([label,fmt(r['rmse'+suffix]),fmt(b['rmse'+suffix]),fmt(r['mae'+suffix]),
                                   fmt(r['r2']),fmt(r['pearson']),fmt(r['bias'+suffix])])+'|')
    lines += ['', 'R²为标准残差平方和定义，允许负值；Pearson与R²先逐试验计算再汇总，近恒定目标的不可定义项不填0。',
        '完整逐试验／自由度结果见[test_metrics.csv](test_metrics.csv)，按动作等权汇总见[metrics_summary.json](metrics_summary.json)。','',
        '## 计算与复现','',
        f'- {len(config["lambdas"])}个λ候选训练与验证耗时：{timing["selection_s"]:.4f} s。',
        f'- 最终重拟合耗时：{timing["final_fit_s"]:.4f} s。',
        f'- 单窗口回归推理中位数：{timing["single_window_inference_median_us"]:.3f} μs；包含特征标准化与目标逆标准化，不含滤波、特征提取和窗口等待。',
        '- 版本、平台、源文件哈希及输入保护核验见[manifest.json](manifest.json)。',
        '- 配置、划分、选参规则、模型及试验元数据合并保存于manifest.json；λ选择表见[validation_search.csv](validation_search.csv)。',
        '- 最终模型为[model.npz](model.npz)，测试预测与参考标签见[test_predictions.npz](test_predictions.npz)。',
        '- 每次仅保留7个文件与13张图，不保存特征缓存、逐窗口CSV或备份。','',
        '## 诊断图','', '[测试汇总](figures/test_summary.png)；全部6条测试记录均导出，未按测试成绩挑选代表。','']
    lines += [f'每张{quantity}图和残差图均为四行两列：左列为训练重复1，右列为测试重复3。',
              '两侧使用同一最终模型；该模型已在重复1＋2上拟合，左列是拟合内效果，不代表泛化性能。','']
    for t in trials:
        if t.split=='test' and t.task in config.get('visualization_tasks',[r['task'] for r in config['cohort']]):
            lines.append(f'- Task {t.task} · trial_{t.trial:03d}：[{quantity}曲线](figures/trial_{t.trial:03d}_{curve_kind}.png)／[残差曲线](figures/trial_{t.trial:03d}_residuals.png)')
    if velocity:
        lines += ['', '## 速度标签','',
            '在500 Hz原生角度的各连续有限片段内，用51点、三阶Savitzky–Golay居中一阶求导；各端排除25点（50 ms），短于51点的片段不生成速度。',
            '质量未通过的有限角度参与求导；不跨NaN或时钟缺口。不对2000 Hz插值角度求导。按原脉冲映射同步，并除以clock_scale将导数换算为肌电时钟上的rad/s。',
            '居中求导是离线参考标签生成，使用目标时刻前后运动信息；肌电输入仍仅使用过去窗口。未增加延迟、预测平滑、限幅或积分。',
            '求导参数在测试前固定。首轮只评价全时段指标，活动阈值和方向正确率暂未引入。']
    lines += ['', '## 解释范围','',
        '仅覆盖1名受试者、6类动作及每类1条测试重复；不代表未见动作、跨受试者或跨日性能。',
        '预测没有后处理、限幅或真实角度输入。运动学质量未通过的有限值也参与训练与测试；肌电零相位滤波使用未来样本。',
        '跨方法角度一致性不是外部真值验证，当前离线指标不证明在线假肢控制效果。本次运行未根据测试结果重新选参；重复3在此前角度实验中已查看，不是全新独立确认数据。','']
    return '\n'.join(lines)


def train_and_evaluate(config, output, tracker,run=None):
    output=Path(output).resolve()
    workflow=[]
    started=perf_counter()
    fitting_trials=load_trials(config,['train','validation'],tracker)
    train=[t for t in fitting_trials if t.split=='train']
    validation=[t for t in fitting_trials if t.split=='validation']
    workflow.append('loaded_train_and_validation_only')
    input_channels=[config['channels'][i]['name'] for i in feature_channel_indices(config)]
    names=feature_names(input_channels,config.get('features'))
    start=perf_counter()
    target=config['target']
    mode=decoding_mode(config)
    if mode=='independent':
        selected={};search=[]
        for column,name in enumerate(config['targets']):
            selected[name],rows=select_model(project_trials(train,[column]),project_trials(validation,[column]),config['lambdas'],target)
            search.extend(dict(decoder_target=name,**row) for row in rows)
    else:selected,search=select_model(train,validation,config['lambdas'],target)
    timing=dict(selection_s=perf_counter()-start)
    write_csv(output/'validation_search.csv',search)
    selection=dict(selected_lambda=selected,criterion='equal mean of two folds, per-trial per-target standardized RMSE',
        strategy='bidirectional_repeat_cv',folds=[dict(fit_repeat=1,validation_repeat=2),dict(fit_repeat=2,validation_repeat=1)],
        tie_rule='larger lambda for exactly equal score',test_loaded=False,search=search)
    workflow.append('selected_lambda_without_test_data')
    fit_x,fit_y,fit_groups=stacked(fitting_trials)
    start=perf_counter()
    model=(RidgeDecoder.fit_independent(fit_x,fit_y,fit_groups,[selected[n] for n in config['targets']],target)
           if mode=='independent' else RidgeDecoder.fit(fit_x,fit_y,fit_groups,selected,target))
    timing['final_fit_s']=perf_counter()-start
    model.save(output/'model.npz',names,config['targets'],feature_parameters=config.get('feature_parameters',{}))
    # Serialization is verified before the test split is loaded.
    reloaded=RidgeDecoder.load(output/'model.npz')
    np.testing.assert_allclose(reloaded.predict(fit_x[:10]),model.predict(fit_x[:10]),atol=1e-12,rtol=0)
    model_metadata=dict(schema=f'tum-ridge-{target}-model-v1',selected_lambda=selected,decoding_mode=mode,
        fit_trials=[t.key for t in fitting_trials],feature_names=names,label_names=config['targets'],
        channels=config['channels'],feature_channels=input_channels,coefficient_shape=list(model.coefficient.shape),
        feature_parameters=config.get('feature_parameters',{}),
        parameters=int(model.coefficient.size+model.intercept.size),
        x_mean=model.x_scaler.mean.tolist(),x_scale=model.x_scaler.scale.tolist(),
        y_mean=model.y_scaler.mean.tolist(),y_scale=model.y_scaler.scale.tolist(),
        constant_features=model.x_scaler.constant.tolist(),constant_targets=model.y_scaler.constant.tolist(),
        baseline=model.baseline_rad.tolist(),target=target,target_unit='rad/s' if target=='velocity' else 'rad',postprocessing='none')
    workflow.append('refit_and_saved_final_model_before_loading_test')
    test=load_trials(config,['test'],tracker)
    if {t.key for t in fitting_trials}&{t.key for t in test}:
        raise ValueError('Test trial leakage')
    workflow.append('loaded_test_after_model_frozen')
    predictions={t.key:model.predict(t.x) for t in test}
    rows=metric_rows(test,predictions,model.baseline_rad,config['targets'],target)
    metrics=aggregate_rows(rows,config['targets'],target)
    write_csv(output/'test_metrics.csv',rows)
    write_json(output/'metrics_summary.json',dict(aggregation='trial metrics averaged within task, then equal tasks',decoding_mode=mode,test=metrics))
    prefix,unit_key,unit = ('dq','velocity_unit','rad/s') if target=='velocity' else ('q','angle_unit','rad')
    suffix='rad_s' if target=='velocity' else 'rad'
    payload={f'{prefix}_reference_{suffix}':np.concatenate([t.y for t in test]),
        f'{prefix}_prediction_{suffix}':np.concatenate([predictions[t.key] for t in test]),
        f'{prefix}_baseline_{suffix}':np.broadcast_to(model.baseline_rad,(sum(len(t.y) for t in test),len(config['targets']))),unit_key:np.array(unit)}
    np.savez_compressed(output/'test_predictions.npz',**payload,
        group=np.concatenate([t.groups for t in test]),t=np.concatenate([t.time for t in test]),
        label_index=np.concatenate([t.label_indices for t in test]),
        flags=np.concatenate([t.flags for t in test]),relative_valid=np.concatenate([t.relative_valid for t in test]),
        label_names=np.array(config['targets']),target=np.array(target),decoding_mode=np.array(mode))
    all_trials=fitting_trials+test
    counts={split:sum(len(t.x) for t in all_trials if t.split==split) for split in ['train','validation','test']}
    for _ in range(10): model.predict(fit_x[:1])
    samples=[]
    for _ in range(1000):
        start=perf_counter();model.predict(fit_x[:1]);samples.append((perf_counter()-start)*1e6)
    timing['single_window_inference_median_us']=float(np.median(samples))
    predictions.update({t.key:model.predict(t.x) for t in train})
    plot_train,plot_test=selected_plot_trials(config,train,test)
    save_figures(output/'figures',plot_test,predictions,model.baseline_rad,metrics,config['targets'],config['step_ms']/1000,plot_train,target,summary_task_count=len(test))
    tracker.verify()
    workflow.append('test_evaluated_without_retuning_and_sources_verified')
    timing['total_s']=perf_counter()-started
    manifest=dict(status='complete',run=run,finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        config=config,source_files=tracker.files,source_files_unchanged=True,workflow=workflow,
        selection=selection,model=model_metadata,trial_metadata=[t.metadata for t in all_trials],
        repeat_by_split={'train':1,'validation':2,'test':3},
        figures=dict(training_repeat=1,test_repeat=3,training_is_in_sample=True,final_fit_repeats=[1,2]),
        counts=counts,reference_window_counts=config.get('reference_window_counts'),
        retained_windows_with_any_relative_invalid={split:sum(int((~t.relative_valid.all(1)).sum())
            for t in all_trials if t.split==split) for split in ['train','validation','test']},
        matches_reference_counts=counts==config['reference_window_counts'] if 'reference_window_counts' in config else None,selected_lambda=selected,
        timing=timing,software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            matplotlib=version('matplotlib'),platform=platform.platform(),processor=platform.processor(),
            blas_threads='entry sets defaults to 1'),
        motion_quality_used_for_filtering=False,test_used_for_model_selection=False,
        outputs={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'REPORT.md').write_text(report_markdown(config,counts,selected,metrics,timing,manifest,all_trials),encoding='utf-8')
    manifest['outputs']['REPORT.md']=sha256(output/'REPORT.md')
    write_json(output/'manifest.json',manifest)
    return dict(counts=counts,selected_lambda=selected,test=metrics)


def publish(staging, destination):
    staging, destination = Path(staging).resolve(), Path(destination).resolve()
    allowed=(PROJECT/'outputs/TUM/motion_decoding').resolve()
    if destination == allowed or not destination.is_relative_to(allowed):
        raise ValueError('Output must be a child of outputs/TUM/motion_decoding/')
    if destination.exists():
        raise FileExistsError(f'Run output already exists: {destination}')
    staging.rename(destination)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--model',choices=['ridge','cnn_lstm','ac_epmsm','nmf_ridge'])
    parser.add_argument('--target',choices=['angle','velocity'])
    parser.add_argument('--output',type=Path,help='main/<model> or experiments/<factor>/<condition>/<model> root; target and Beijing time are appended')
    parser.add_argument('--dropout',type=float,help='CNN-LSTM only: override network.dropout for this run, without editing the config file')
    parser.add_argument('--decoding-mode',choices=['joint','independent'],help='Override joint or independent per-target training')
    parser.add_argument('--features',nargs='+',choices=SUPPORTED_FEATURES,
                        help='Ordered feature selection; overrides config features (default: RMS MAV WL)')
    parser.add_argument('--check-data',action='store_true',help='Validate selected trials and count windows without fitting or saving')
    args=parser.parse_args(argv)
    config_path=args.config or PROJECT/f'configs/motion_decoding/main/{args.model or "ridge"}.json'
    try:config=load_config(config_path,args.target)
    except ValueError as error:parser.error(str(error))
    if args.decoding_mode is not None:config['decoding_mode']=args.decoding_mode
    if args.model is not None and args.model!=config['model']:
        parser.error('--model differs from the configuration model')
    if args.target is not None and args.target != config['target']:
        parser.error('--target differs from the configuration target')
    if args.features is not None:
        if config['model']!='ridge':parser.error('--features only applies to Ridge')
        config['features'] = args.features
    if args.dropout is not None:
        if config['model']!='cnn_lstm':parser.error('--dropout only applies to CNN-LSTM')
        from .models.cnn_lstm import validate_dropout
        try:
            config.setdefault('network',{})['dropout']=validate_dropout(args.dropout)
        except ValueError as error:
            parser.error(str(error))
    # Command-line ablations of the main config also receive their own experiment root.
    if config.get('experiment',{}).get('scope')=='main':
        overrides=[]
        if args.dropout is not None:
            tag='p'+(format(args.dropout,'.10g').replace('.','') if args.dropout else '00')
            overrides.append(('dropout',tag))
        if args.features is not None:overrides.append(('feature_set','_'.join(v.lower() for v in args.features)))
        if args.decoding_mode is not None:overrides.append(('decoding_mode',args.decoding_mode))
        if overrides:
            factor,condition=overrides[0] if len(overrides)==1 else ('cli_overrides','_'.join(f'{a}_{b}' for a,b in overrides))
            config['experiment']=dict(scope='experiment',factor=factor,condition=condition,overrides=dict(overrides))
            config['output']=f'outputs/TUM/motion_decoding/experiments/{factor}/{condition}/{config["model"]}'
    if config['model']=='nmf_ridge':
        from .nmf_pipeline import run as run_nmf
        return run_nmf(config, config_path, args.output, args.check_data)
    if config['model']=='ac_epmsm':
        if args.features is not None or args.dropout is not None or args.decoding_mode not in (None,'joint'):
            parser.error('AC-EPMSM-Q uses fixed RMS input and joint angle outputs')
        from .ac_epmsm_pipeline import run as run_ac_epmsm
        return run_ac_epmsm(config,config_path,args.output,args.check_data)
    validate_config(config)
    neural=config['model']=='cnn_lstm'
    if neural:
        from .neural_pipeline import validate_neural_config
        validate_neural_config(config)
    tracker=SourceTracker()
    tracker.register(config_path)
    for p in sorted(Path(__file__).parent.rglob('*.py')): tracker.register(p)
    tracker.register(PROJECT/'scripts/train_decoder.py')
    for name in ['requirements.txt','src/visualization/emg/data.py','src/visualization/emg/plotting.py',
                 'src/task_metadata.py','src/motion_reconstruction/paths.py',
                 'src/motion_reconstruction/tum_native/emg_alignment.py',
                 'src/motion_reconstruction/tum_native/schema.py',
                 'src/motion_reconstruction/tum_native/anchored_quality.py',
                 'src/motion_reconstruction/common/emg_sync.py']:
        tracker.register(PROJECT/name)
    if args.check_data:
        trials=load_trials(config,['train','validation','test'],tracker,representation=config.get('input_representation','waveform') if neural else 'features')
        tracker.verify()
        print(json.dumps({s:sum(len(t.x) for t in trials if t.split==s) for s in ['train','validation','test']}))
        return
    try:output_root=resolve_output_root(config,args.output.resolve() if args.output else None,PROJECT)
    except ValueError as error:parser.error(str(error))
    destination,run=new_run(output_root,target=config['target'])
    destination.parent.mkdir(parents=True,exist_ok=True)
    print(f'Run output: {destination}',flush=True)
    with TemporaryDirectory(prefix='.decoder-run-',dir=destination.parent) as temporary:
        staging=Path(temporary)/destination.name
        staging.mkdir()
        if neural:
            from .neural_pipeline import train_and_evaluate as train_neural
            result=train_neural(config,staging,tracker,run=run)
        else:
            result=train_and_evaluate(config,staging,tracker,run=run)
        publish(staging,destination)
    print(json.dumps(dict(output=str(destination),**result),ensure_ascii=True))
