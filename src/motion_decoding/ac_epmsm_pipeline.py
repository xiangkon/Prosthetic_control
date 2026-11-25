"""Configured six-task angle-only engineering validation with matched evaluation."""
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import platform
import numpy as np
import scipy

from src.motion_reconstruction.paths import PROJECT
from src.motion_reconstruction.tum_native.schema import sha256
from src.motion_reconstruction.tum_native.schema import Q_NAMES
from .data import SourceTracker,project_path
from .runs import new_run
from .configuration import output_root
from .ac_epmsm_anatomy import fixed_prior
from .ac_epmsm_data import load_sequences,fit_statistics,pack,predictions
from .models.ac_epmsm import fit,rollout
from .evaluation import metric_rows,aggregate_rows,write_csv,save_figures,target_labels
from .pipeline import write_json,publish

METHOD='ac_epmsm_q'
METRICS=('rmse_deg','mae_deg','bias_deg','r2','pearson')


def clean(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def seed_summary(by_seed,targets,method=METHOD):
    mean=copy.deepcopy(next(iter(by_seed.values())));std=copy.deepcopy(mean)
    for kind in (method,'mean_baseline'):
        for name in targets:
            for metric in METRICS:
                values=[s[kind][name][metric] for s in by_seed.values() if s[kind][name][metric] is not None]
                mean[kind][name][metric]=float(np.mean(values)) if values else None
                std[kind][name][metric]=float(np.std(values,ddof=1)) if len(values)>1 else None
    return mean,std


def compare_saved(config,trials,baseline,tracker):
    expected=dict(group=np.concatenate([t.groups for t in trials]),t=np.concatenate([t.time for t in trials]),
        label_index=np.concatenate([t.label_indices for t in trials]),q_reference_rad=np.concatenate([t.y for t in trials]),
        flags=np.concatenate([t.flags for t in trials]),relative_valid=np.concatenate([t.relative_valid for t in trials]))
    result={}
    for method,root in config.get('comparison_runs',{}).items():
        path=project_path(root)/'test_predictions.npz';tracker.register(path)
        with np.load(path,allow_pickle=False) as z:
            if z['label_names'].tolist()!=config['targets'] or z['angle_unit'].item()!='rad':raise ValueError('Reference label order/unit mismatch')
            for key,value in expected.items():np.testing.assert_array_equal(z[key],value,err_msg=f'{method}: {key}')
            if 'start_index' in z:np.testing.assert_array_equal(z['start_index'],np.concatenate([t.start_indices for t in trials]))
            values=z['q_prediction_rad'];values=values[None] if values.ndim==2 else values
            summaries=[]
            for p in values:
                offset=0;pred={}
                for t in trials:pred[t.key]=p[offset:offset+len(t.y)];offset+=len(t.y)
                summaries.append(aggregate_rows(metric_rows(trials,pred,baseline,config['targets'],method=method),config['targets'],method=method)[method])
            result[method]=dict(source=str(path),sha256=sha256(path),matched_windows=len(expected['t']),
                all_indices_and_labels_exact=True,seeds=len(values),mean={name:{metric:float(np.mean([s[name][metric] for s in summaries]))
                if all(s[name][metric] is not None for s in summaries) else None for metric in METRICS} for name in config['targets']})
    return result


def train_evaluate(config,output,tracker,audit,r,run):
    started=perf_counter();settings=config['training'];targets=config['targets']
    development=load_sequences(config,['train','validation'],tracker)
    first=[s for s in development if s.trial.split=='train'];second=[s for s in development if s.trial.split=='validation']
    cv=[];history=[]
    for fold,training,validation in [('repeat1_to_repeat2',first,second),('repeat2_to_repeat1',second,first)]:
        stats=fit_statistics(training);a,y,w,_=pack(training,stats);val=pack(validation,stats)
        for seed in settings['seeds']:
            print(f'AC CV {fold} seed={seed}',flush=True)
            _,rows,info=fit(a,y,w,r,stats,settings,seed,val)
            cv.append(dict(fold=fold,statistics=clean(stats),**info))
            history.extend(dict(phase='cross_validation',fold=fold,seed=seed,**row) for row in rows)
    iterations=max(1,min(settings['dynamic_maxiter'],math.ceil(np.median([s['best_iteration'] for s in cv]))))
    print(f'AC selected iterations={iterations}; test still unloaded',flush=True)
    stats=fit_statistics(development);fitting_pack=pack(development,stats)
    parameters=[];final=[]
    for seed in settings['seeds']:
        print(f'AC final seed={seed}',flush=True)
        p,rows,info=fit(*fitting_pack[:3],r,stats,settings,seed,fixed_iterations=iterations)
        parameters.append(p);final.append(info)
        history.extend(dict(phase='final',fold='combined_repeat1_2',seed=seed,**row) for row in rows)
    parameters=np.array(parameters)
    np.savez_compressed(output/'model.npz',schema=np.array('tum-ac-epmsm-q-v1'),parameters=parameters,R=r,
        b=stats['b'],s=stats['s'],seeds=np.array(settings['seeds']),label_names=np.array(targets),
        angle_unit=np.array('rad'),config_json=np.array(json.dumps(config)),statistics_json=np.array(json.dumps(clean(stats))))
    with np.load(output/'model.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['parameters'],parameters);np.testing.assert_array_equal(z['R'],r)
        for p,saved in zip(parameters,z['parameters']):
            np.testing.assert_array_equal(rollout(fitting_pack[0][:3],p,r)[0],rollout(fitting_pack[0][:3],saved,z['R'])[0])
    # No optimization or normalization updates are performed after this point.
    test=load_sequences(config,['test'],tracker);test_pack=pack(test,stats)
    trials=[s.trial for s in test];train_trials=[s.trial for s in first]
    if {t.key for t in trials}&{s.trial.key for s in development}:raise ValueError('Trial leakage')
    counts={split:sum(len(s.trial.y) for s in development+test if s.trial.split==split) for split in ('train','validation','test')}
    if config.get('reference_window_counts') and counts!=config['reference_window_counts']:raise ValueError(f'Window counts differ: {counts}')
    baseline=np.mean([s.trial.y.mean(0) for s in development],axis=0)
    rows=[];by_seed={};predictions_by_seed={};cold={};min_eigenvalues=[]
    for seed,p in zip(settings['seeds'],parameters):
        q,z,b,K,_=rollout(test_pack[0],p,r)
        pred=predictions(test,q);predictions_by_seed[seed]=pred
        values=metric_rows(trials,pred,baseline,targets,method=METHOD)
        by_seed[str(seed)]=aggregate_rows(values,targets,method=METHOD)
        rows.extend(dict(seed=seed,**v) for v in values if v['method']==METHOD)
        min_eigenvalues.append(float(np.linalg.eigvalsh(K).min()))
        cold[str(seed)]={}
        for limit in (.2,.5,1.):
            errors=[]
            for s in test:
                age=np.empty(len(s.starts))
                for ix in s.segments:age[ix]=np.arange(len(ix))*.01
                mask=age[s.evaluation_positions]<limit
                if mask.any():errors.extend(np.rad2deg(pred[s.trial.key][mask]-s.trial.y[mask]).tolist())
            cold[str(seed)][str(limit)]=dict(windows=len(errors),pooled_rmse_deg=float(np.sqrt(np.mean(np.array(errors)**2))) if errors else None)
    rows.extend(dict(seed='',**v) for v in values if v['method']=='mean_baseline')
    mean,std=seed_summary(by_seed,targets);comparison=compare_saved(config,trials,baseline,tracker)
    representative=predictions_by_seed[42].copy()
    rep_index=settings['seeds'].index(42)
    training_pred=predictions(development,rollout(fitting_pack[0],parameters[rep_index],r)[0])
    representative.update(training_pred)
    save_figures(output/'figures',trials,representative,baseline,mean,targets,.01,train_trials,
        method=METHOD,prediction_label='AC-EPMSM-Q',summary_std=std,
        figure_note='曲线seed42；汇总三种子均值±标准差；文档固定先验验证版')
    write_csv(output/'test_metrics.csv',rows);write_csv(output/'validation_search.csv',history)
    payload=dict(q_reference_rad=np.concatenate([t.y for t in trials]),
        q_prediction_rad=np.stack([np.concatenate([predictions_by_seed[s][t.key] for t in trials]) for s in settings['seeds']]),
        q_baseline_rad=np.broadcast_to(baseline,(counts['test'],4)),seeds=np.array(settings['seeds']),
        group=np.concatenate([t.groups for t in trials]),t=np.concatenate([t.time for t in trials]),
        start_index=np.concatenate([t.start_indices for t in trials]),label_index=np.concatenate([t.label_indices for t in trials]),
        flags=np.concatenate([t.flags for t in trials]),relative_valid=np.concatenate([t.relative_valid for t in trials]),
        label_names=np.array(targets),angle_unit=np.array('rad'))
    np.savez_compressed(output/'test_predictions.npz',**payload)
    write_json(output/'metrics_summary.json',dict(mean=mean,std=std,by_seed=by_seed,comparison=comparison,cold_start=cold,
        aggregation='trial and angle equal weight; seeds sample std ddof=1',cold_start_aggregation='pooled angle/window RMSE, time since EMG segment start'))
    tracker.verify()
    active=np.concatenate([np.column_stack([((np.maximum(0,(s.rms-stats['b'])/(stats['s']-stats['b'])))[:,0:2]).mean(1),
        ((np.maximum(0,(s.rms-stats['b'])/(stats['s']-stats['b'])))[:,2:4]).mean(1),np.maximum(0,(s.rms-stats['b'])/(stats['s']-stats['b']))[:,4:]]) for s in development])
    singular=np.linalg.svd(active-active.mean(0),compute_uv=False)
    exceedance={split:(np.concatenate([np.maximum(0,(s.rms-stats['b'])/(stats['s']-stats['b'])) for s in development+test if s.trial.split==split])>1).mean(0).tolist() for split in counts}
    manifest=dict(schema='tum-ac-epmsm-q-validation-v1',status='complete',run=run,config=config,prior_audit=audit,
        counts=counts,sequence_counts={split:sum(len(s.starts) for s in development+test if s.trial.split==split) for split in counts},
        segment_counts={split:sum(len(s.segments) for s in development+test if s.trial.split==split) for split in counts},
        cross_validation=cv,selected_final_iterations=iterations,final_training=final,statistics=clean(stats),
        test_used_for_model_selection=False,state_uses_true_angles=False,supervision='angle_only',
        comparison=comparison,source_files=tracker.files,source_files_unchanged=True,
        trial_metadata=[s.trial.metadata for s in development+test],quality_used_for_filtering=False,
        diagnostics=dict(normalized_rms_above_one_fraction_by_split=exceedance,min_eigenvalue_by_seed=min_eigenvalues,activation_correlation=np.corrcoef(active.T).tolist(),activation_singular_values=singular.tolist(),
                         activation_condition_number=float(singular[0]/singular[-1]) if singular[-1]>1e-12 else None),
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,dtype='float64',optimizer='L-BFGS-B with exact discrete adjoint'),
        timing=dict(total_s=perf_counter()-started))
    report(config,output,manifest,mean,std,comparison)
    manifest['outputs']={p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file()}
    write_json(output/'manifest.json',clean(manifest))
    return dict(counts=counts,iterations=iterations,test=mean[METHOD])


def report(config,output,manifest,mean,std,comparison):
    lines=[f'# 受试者{config["subject"]:03d}六动作 AC-EPMSM-Q 验证','',
        'Task '+ '、'.join(str(r['task']) for r in config['cohort'])+'；重复1、2双向独立验证，确定停止迭代数后合并重拟合；重复3仅评估。三个种子42、2026、3407，只使用角度监督。',
        '输入为200 ms十通道带通肌电的RMS，10 ms步长；按训练试验等权P5/P99归一化，融合为八个非负激活代理。24参数一阶模型使用固定文档力臂先验与隐式欧拉完整连续段递推；初态由首窗激活平衡点生成。',
        f'共同角度窗口数：{manifest["counts"]}；EMG递推窗口数：{manifest["sequence_counts"]}。标签缺失不打断状态；评分严格使用既有角度模型的共同索引。',
        f'静态初始化每次最多500次L-BFGS-B迭代；动态开发最多300次。正则权重固定0.001，独立训练折拟合归一化与目标尺度。六个折／种子最佳迭代数中位数向上取整为{manifest["selected_final_iterations"]}，最终按此上限重拟合，优化器可提前达到固定收敛条件。','',
        '## 角度结果','',
        '先逐试验／角度计算，再按动作等权；三种子均值±样本标准差。R²为1−SSE/SST，保留负值。','',
        '| 角度 | RMSE（°） | 标准R² | Pearson r |','|---|---:|---:|---:|']
    for label,name in zip(target_labels(config['targets']),config['targets']):
        lines.append('|'+ '|'.join([label,*[f'{mean[METHOD][name][m]:.4f} ± {std[METHOD][name][m]:.4f}' for m in ('rmse_deg','r2','pearson')]])+'|')
    lines+=['',f'## {manifest["counts"]["test"]}个留出窗口的模型汇总','','| 方法 | 四角平均RMSE（°） | 平均R² | 平均Pearson r |','|---|---:|---:|---:|']
    sources={METHOD:mean[METHOD],**{k:v['mean'] for k,v in comparison.items()}}
    for method,metrics in sources.items():lines.append('|'+ '|'.join([method,*[f'{np.mean([metrics[n][m] for n in config["targets"]]):.4f}' for m in ('rmse_deg','r2','pearson')]])+'|')
    lines+=['','对照已逐点核对试验、时间、标签索引、角度、质量位和输出顺序；CNN-LSTM还核对窗口起点。具体来源与哈希在manifest中。Ridge为所列目录的历史单向验证模型；CNN-LSTM与本模型采用各自开发规则。AC-EPMSM具有跨窗状态，不能仅据此对照把差异归因为解剖先验。',
        '重复3已用于既往多轮方法评价，本次为既有固定留出集上的新增方法对照。','',
        '## 坐标与适用范围','',
        f'冻结骨架有限扰动得到符号映射S={manifest["prior_audit"]["signs"]}：肘弯曲增加、右臂近端轴旋转约定、手端向掌侧及桡侧位移。依据与数值保存于prior_audit，不使用测试误差选择符号。',
        '本版本使用指导文档附录A的系数与黄金值；原始Ramsay勘误PDF未在本地获得，尚未完成原表图像独立核查。native零位不是解剖零位，前臂为技术段扭转代理；符号检查不等于解剖坐标等价验证。FCR/PL混合通道采用FCR先验，ECR采用长短肌力臂均值。当前输出属于固定文档先验的工程验证，不提供真实肌肉力、力矩或刚度辨识结论。',
        '模型包含两个耦合二自由度模块，未显式建模重力、惯量、外载和跨肘腕耦合；静态拟合仅作为动态参数初值。无独立可信静息记录时使用训练P5，不把Task 0自动解释为完全静息。',
        '冷启动0.2/0.5/1秒的共同评价窗口误差见metrics_summary；主指标包含所有共同有效窗口，不删除首帧。参数边界与跨种子取值、肌电共线性见manifest。机制消融和参数敏感性辨识不属于本次Q验证结果。','',
        '## 图片与文件','',
        '曲线固定seed42，四行两列：左重复1拟合内、右重复3留出；每个角度子图标注RMSE、标准R²和Pearson r。','',
        '[测试汇总](figures/test_summary.png)','']
    for row in config['cohort']:lines.append(f'- Task {row["task"]}：[角度对照](figures/trial_{row["test"]:03d}_angles.png)／[残差](figures/trial_{row["test"]:03d}_residuals.png)。')
    lines+=['','根目录仅保留REPORT.md、manifest.json、model.npz、validation_search.csv、test_metrics.csv、metrics_summary.json、test_predictions.npz七个文件及13张图；不写入原始数据或重建结果，不保存窗口缓存。',f'总耗时{manifest["timing"]["total_s"]:.1f}秒。','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def run(config,config_path,output_override=None,check_data=False):
    if config['model']!='ac_epmsm' or config['target']!='angle':raise ValueError('This validation supports angle-only Q')
    if (config['targets']!=Q_NAMES[3:] or config['decoding_mode']!='joint'
            or (config['sample_rate_hz'],config['window_ms'],config['step_ms'])!=(2000.,200.,10.)
            or config['training']['seeds']!=[42,2026,3407]):raise ValueError('Expected fixed four-angle, 200ms/10ms, three-seed Q protocol')
    from .data import validate_config
    validate_config(dict(config,model='cnn_lstm'))
    if len(config['cohort'])!=6:raise ValueError('Expected six complete tasks')
    if config['prior']['scope']!='document_prior_engineering_validation' or config['prior']['original_pdf_verified'] or config['prior']['anatomical_equivalence_verified']:
        raise ValueError('Only explicitly documented engineering-prior scope is supported')
    tracker=SourceTracker();tracker.register(config_path)
    for p in (PROJECT/'src/motion_decoding').rglob('*.py'):tracker.register(p)
    tracker.register(PROJECT/'scripts/train_decoder.py')
    path=project_path(config['reconstruction_root'])/f'subj_{config["subject"]:03d}/model.json';tracker.register(path)
    r,audit=fixed_prior(json.loads(path.read_text(encoding='utf-8')),config['prior']['native_signs'])
    if check_data:
        seq=load_sequences(config,['train','validation','test'],tracker)
        counts={split:sum(len(s.trial.y) for s in seq if s.trial.split==split) for split in ('train','validation','test')}
        if config.get('reference_window_counts') and counts!=config['reference_window_counts']:raise ValueError(counts)
        tracker.verify();print(json.dumps(dict(scope=config['prior']['scope'],counts=counts,audit=audit)),flush=True);return
    root=output_root(config,output_override)
    destination,run_info=new_run(root,target=config['target']);root.mkdir(parents=True,exist_ok=True)
    print(f'AC output: {destination}',flush=True)
    with TemporaryDirectory(prefix='.ac-run-',dir=root) as temp:
        staging=Path(temp)/destination.name;staging.mkdir()
        result=train_evaluate(config,staging,tracker,audit,r,run_info)
        publish(staging,destination)
    print(json.dumps(dict(output=str(destination),**result)),flush=True)
