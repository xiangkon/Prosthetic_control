"""Six-task, joint four-angle NMF-Ridge development and frozen-test evaluation."""
from itertools import combinations
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_info

from src.motion_reconstruction.paths import PROJECT
from .data import SourceTracker, load_trials, project_path, stacked, validate_config
from .evaluation import aggregate_rows, metric_rows, save_figures, write_csv
from .models.nmf_ridge import NmfRidgeDecoder, activation, fit_dictionary, load_models, save_models
from .models.ridge import trial_weights
from .pipeline import publish, write_json
from .runs import new_run
from .configuration import output_root


def validate_nmf_config(config):
    validate_config(config)
    if (config['target'] != 'angle' or config['decoding_mode'] != 'joint'
            or config['features'] != ['RMS'] or len(config['targets']) != 4
            or config.get('nmf_standardization') != 'trial_weighted_mean_std'):
        raise ValueError('NMF v001 supports joint four-angle RMS decoding with weighted standardization')
    settings = config['nmf']
    for key, upper in [('ranks', 10), ('seeds', 2**32-1)]:
        values = settings[key]
        if (not values or len(set(values)) != len(values)
                or any(type(v) is not int or not (1 <= v <= upper) for v in values)):
            raise ValueError(f'Invalid NMF {key}')
    if len(settings['seeds']) != 3 or settings['seeds'][0] != 42:
        raise ValueError('Three seeds required, with representative seed 42 first')
    if (type(settings['max_iter']) is not int or type(settings['retry_max_iter']) is not int
            or not 0 < settings['max_iter'] < settings['retry_max_iter']
            or settings['tol'] != 1e-5 or settings['nnls_maxiter_factor'] != 30):
        raise ValueError('Expected fixed tolerance/NNLS policy and increasing iteration limits')


def converged_dictionary(x, groups, rank, seed, settings):
    result = fit_dictionary(x, groups, rank, seed, settings['max_iter'])
    initial = dict(result[3])
    if not initial['converged']:
        result = fit_dictionary(x, groups, rank, seed, settings['retry_max_iter'])
    result[3]['initial_fit'] = initial
    if not result[3]['converged']:
        raise RuntimeError(f'NMF K={rank}, seed={seed} unconverged at retry limit')
    return result


def vaf(x, scale, dictionary, groups):
    _, residual = activation(x, scale, dictionary)
    weights = trial_weights(groups)
    numerator = weights @ (residual**2)
    denominator = weights @ ((x/scale)**2)
    channel = [float(1-a/b) if b > 1e-24 else None for a,b in zip(numerator, denominator)]
    return dict(global_vaf=float(1-numerator.sum()/denominator.sum()) if denominator.sum() > 1e-24 else None,
                channel_vaf=channel, scaled_weighted_sse=float(numerator.sum()))


def dictionary_match(left, right):
    left = left / np.linalg.norm(left, axis=0)
    right = right / np.linalg.norm(right, axis=0)
    a,b = linear_sum_assignment(-(left.T @ right))
    scores = np.sum(left[:,a]*right[:,b], axis=0)
    return dict(mean=float(scores.mean()), minimum=float(scores.min()),
                pairs=np.column_stack([a,b]).tolist(), cosine=scores.tolist())


def search_models(train, validation, config):
    settings = config['nmf']
    rows, dictionaries = [], {}
    for fold, fitting, held in [('repeat1_to_repeat2',train,validation),('repeat2_to_repeat1',validation,train)]:
        x,y,groups = stacked(fitting)
        vx,_,vgroups = stacked(held)
        for rank in settings['ranks']:
            for seed in settings['seeds']:
                print(f'NMF development {fold}, K={rank}, seed={seed}', flush=True)
                start = perf_counter()
                try:
                    scale,dictionary,h,info = converged_dictionary(x,groups,rank,seed,settings)
                    diagnostics = vaf(vx,scale,dictionary,vgroups)
                    train_diagnostics = vaf(x,scale,dictionary,groups)
                    dictionaries[(fold,rank,seed)] = (scale,dictionary)
                    # Validation activation is computed once per dictionary, reused for all lambdas.
                    held_h = [activation(t.x,scale,dictionary)[0] for t in held]
                    for regularization in config['lambdas']:
                        model = NmfRidgeDecoder.fit_regression(x,y,groups,scale,dictionary,regularization,h)
                        per_target = np.mean([np.sqrt(np.mean(((model.predict_activation(a)-t.y)
                            /model.y_scaler.scale)**2,axis=0)) for t,a in zip(held,held_h)],axis=0)
                        rows.append(dict(fold=fold,seed=seed,rank=rank,regularization=regularization,
                            status='ok',error='',score=float(per_target.mean()),
                            **{f'target_{j}_standardized_rmse':float(v) for j,v in enumerate(per_target)},
                            train_vaf=train_diagnostics['global_vaf'],validation_vaf=diagnostics['global_vaf'],
                            iterations=info['iterations'],max_iter=info['max_iter'],
                            initial_converged=info['initial_fit']['converged'],
                            fit_seconds=perf_counter()-start))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    for regularization in config['lambdas']:
                        rows.append(dict(fold=fold,seed=seed,rank=rank,regularization=regularization,
                            status='failed',error=str(error),score=None,
                            **{f'target_{j}_standardized_rmse':None for j in range(4)},
                            train_vaf=None,validation_vaf=None,iterations=None,max_iter=None,
                            initial_converged=False,fit_seconds=perf_counter()-start))
    candidates = []
    for rank in settings['ranks']:
        for regularization in config['lambdas']:
            subset = [r for r in rows if r['rank']==rank and r['regularization']==regularization]
            if len(subset)==2*len(settings['seeds']) and all(r['status']=='ok' for r in subset):
                candidates.append(dict(rank=rank,regularization=regularization,
                                       score=float(np.mean([r['score'] for r in subset]))))
    if not candidates:
        raise RuntimeError('No complete converged NMF candidate across both folds and all seeds')
    best = min(c['score'] for c in candidates)
    selected = min((c for c in candidates if c['score'] <= best+1e-10),
                   key=lambda c:(c['rank'],-c['regularization']))
    return selected,rows,dictionaries


def summarize_seeds(per_seed, targets):
    result = {}
    for target in targets:
        result[target] = {}
        for metric in ('rmse_deg','mae_deg','r2','pearson','bias_deg'):
            values = [m['nmf_ridge'][target][metric] for m in per_seed]
            valid = [v for v in values if v is not None]
            result[target][metric] = dict(mean=float(np.mean(valid)) if valid else None,
                std=float(np.std(valid,ddof=1)) if len(valid)>1 else None,defined_seeds=len(valid))
    return result


def diagnostics(model, trials):
    x,y,groups = stacked(trials)
    h,_ = activation(x,model.rms_scale,model.dictionary)
    weights = trial_weights(groups)
    hm,ym = weights@h,weights@y
    hc,yc = h-hm,y-ym
    variance = weights@(hc*hc)
    covariance = hc.T@(weights[:,None]*hc)
    cross = yc.T@(weights[:,None]*hc)
    def normalized(matrix, denominator):
        return [[float(a/b) if b>1e-24 else None for a,b in zip(row,den)]
                for row,den in zip(matrix,denominator)]
    return dict(vaf=vaf(x,model.rms_scale,model.dictionary,groups),
        per_trial_vaf={t.key:vaf(t.x,model.rms_scale,model.dictionary,t.groups) for t in trials},
        dictionary_rank=int(np.linalg.matrix_rank(model.dictionary)),
        dictionary_condition=float(np.linalg.cond(model.dictionary)),
        activation_variance=variance.tolist(),near_zero_activation_fraction=(weights@(h<=1e-12)).tolist(),
        activation_correlation=normalized(covariance,np.sqrt(variance[:,None]*variance[None,:])),
        target_activation_correlation=normalized(cross,np.sqrt((weights@(yc*yc))[:,None]*variance[None,:])))


def extra_figures(directory, models, seeds, config, search, test):
    import matplotlib.pyplot as plt
    # Scaled-space dictionary weights are compared only within their fitted channel scales.
    fig,axes = plt.subplots(1,len(models),figsize=(13,5),layout='constrained')
    for ax,model,seed in zip(axes,models,seeds):
        picture=ax.imshow(model.dictionary,aspect='auto',vmin=0,vmax=1,cmap='Blues')
        ax.set_yticks(range(10),[c['name'] for c in config['channels']])
        ax.set_xticks(range(model.dictionary.shape[1]),range(1,model.dictionary.shape[1]+1))
        ax.set(xlabel='Synergy',title=f'Seed {seed}')
    fig.colorbar(picture,ax=axes,label='L2-normalized scaled RMS weight')
    fig.savefig(directory/'synergy_dictionary.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for rank in config['nmf']['ranks']:
        rows=[r for r in search if r['rank']==rank and r['status']=='ok']
        if not rows:continue
        # VAF does not depend on lambda: retain one row per fold/seed.
        unique={(r['fold'],r['seed']):r for r in rows}
        axes[0].scatter([rank]*len(unique),[r['validation_vaf'] for r in unique.values()],color='#718ca8',alpha=.7)
        scores=[np.mean([r['score'] for r in rows if r['regularization']==lam]) for lam in config['lambdas']]
        axes[1].scatter(rank,min(scores),color='#426784')
    axes[0].set(xlabel='K',ylabel='Validation non-centered VAF')
    axes[1].set(xlabel='K',ylabel='Best mean validation standardized RMSE')
    fig.savefig(directory/'nmf_selection.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout='constrained')
    for ax,t in zip(axes.flat,test):
        h,_=activation(t.x,models[0].rms_scale,models[0].dictionary)
        breaks=np.r_[0,np.flatnonzero(np.diff(t.time_relative)>.015)+1,len(h)]
        for j in range(h.shape[1]):
            for segment,(a,b) in enumerate(zip(breaks[:-1],breaks[1:])):
                ax.plot(t.time_relative[a:b],h[a:b,j],lw=.8,label=f'H{j+1}' if segment==0 else None)
        ax.set(title=f'Task {t.task}, repeat 3, seed 42',xlabel='Time (s)',ylabel='Activation')
    axes.flat[0].legend(ncol=4,fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.35))
    fig.savefig(directory/'synergy_activation.png',dpi=180);plt.close(fig)


def train_and_evaluate(config, output, tracker, run_info):
    start=perf_counter()
    development=load_trials(config,['train','validation'],tracker)
    train=[t for t in development if t.split=='train']
    validation=[t for t in development if t.split=='validation']
    selected,search,dictionaries=search_models(train,validation,config)
    write_csv(output/'validation_search.csv',search)
    x,y,groups=stacked(development)
    seeds=config['nmf']['seeds']
    models,fit_info=[],[]
    for seed in seeds:
        scale,dictionary,h,info=converged_dictionary(x,groups,selected['rank'],seed,config['nmf'])
        models.append(NmfRidgeDecoder.fit_regression(x,y,groups,scale,dictionary,selected['regularization'],h))
        fit_info.append(info)
    save_models(output/'model.npz',models,seeds,config['targets'],[c['name'] for c in config['channels']])
    reloaded=load_models(output/'model.npz')
    for original,loaded in zip(models,reloaded):
        np.testing.assert_allclose(original.predict(x),loaded.predict(x),atol=1e-10,rtol=1e-8)
    # All final dictionaries and regressors are frozen before loading repeat 3.
    test=load_trials(config,['test'],tracker)
    if {t.key for t in development}&{t.key for t in test}:
        raise ValueError('Trial leakage into the frozen test set')
    predictions=[{t.key:m.predict(t.x) for t in test} for m in reloaded]
    rows=[];per_seed=[]
    for seed,model,prediction in zip(seeds,reloaded,predictions):
        seed_rows=metric_rows(test,prediction,model.baseline_rad,config['targets'],method='nmf_ridge')
        rows.extend(dict(seed=seed,**r) for r in seed_rows)
        per_seed.append(aggregate_rows(seed_rows,config['targets'],method='nmf_ridge'))
    write_csv(output/'test_metrics.csv',rows)
    summary=summarize_seeds(per_seed,config['targets'])
    diag={str(seed):{split:diagnostics(m,trials) for split,trials in
          [('development',development),('test',test)]} for seed,m in zip(seeds,reloaded)}
    stability={}
    for (i,left),(j,right) in combinations(enumerate(reloaded),2):
        stability[f'final_{seeds[i]}_vs_{seeds[j]}']=dictionary_match(
            left.rms_scale[:,None]*left.dictionary,right.rms_scale[:,None]*right.dictionary)
    for seed in seeds:
        a,wa=dictionaries[('repeat1_to_repeat2',selected['rank'],seed)]
        b,wb=dictionaries[('repeat2_to_repeat1',selected['rank'],seed)]
        stability[f'cross_fold_{seed}']=dictionary_match(a[:,None]*wa,b[:,None]*wb)
    tx=np.concatenate([t.x for t in test]);target=np.concatenate([t.y for t in test])
    activations,residuals=zip(*(activation(tx,m.rms_scale,m.dictionary) for m in reloaded))
    np.savez_compressed(output/'test_predictions.npz',q_reference_rad=target,
        q_prediction_rad=np.stack([np.concatenate([p[t.key] for t in test]) for p in predictions]),
        q_baseline_rad=np.broadcast_to(reloaded[0].baseline_rad,target.shape),
        angle_unit=np.array('rad'),seeds=np.array(seeds),label_names=np.array(config['targets']),
        group=np.concatenate([t.groups for t in test]),t=np.concatenate([t.time for t in test]),
        label_index=np.concatenate([t.label_indices for t in test]),
        start_index=np.concatenate([t.start_indices for t in test]),
        flags=np.concatenate([t.flags for t in test]),relative_valid=np.concatenate([t.relative_valid for t in test]),
        synergy_activation=np.stack(activations),emg_reconstruction_residual=np.stack(residuals))
    # Full raw-window timing includes RMS, scaling, NNLS and the regressor, one seed at a time.
    from .features import extract_features
    waveform=load_trials(config,['test'],tracker,representation='waveform')
    timings={}
    for seed,model in zip(seeds,reloaded):
        windows=[t.signal[s:s+400].astype(np.float64) for t in waveform for s in t.start_indices][::10]
        for window in windows[:20]:model.predict(extract_features(window,np.array([0]),400,['RMS']))
        elapsed=[]
        for window in windows:
            before=perf_counter();model.predict(extract_features(window,np.array([0]),400,['RMS']))
            elapsed.append((perf_counter()-before)*1000)
        timings[str(seed)]=dict(median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
            samples=len(elapsed),warmup=min(20,len(windows)),boundary='400x10 raw window RMS + scale + NNLS + Ridge; excludes offline filter and I/O')
    del waveform
    figures=output/'figures'
    pred_for_plot=dict(predictions[0]);pred_for_plot.update({t.key:reloaded[0].predict(t.x) for t in train})
    plot_summary={'nmf_ridge':{name:{metric:values['mean'] for metric,values in d.items()}
                  for name,d in summary.items()},'mean_baseline':per_seed[0]['mean_baseline']}
    plot_std={'nmf_ridge':{name:{metric:values['std'] for metric,values in d.items()}
              for name,d in summary.items()}}
    plot_std['mean_baseline']={name:{metric:0. for metric in ('rmse_deg','r2','pearson')}
                               for name in config['targets']}
    save_figures(figures,test,pred_for_plot,reloaded[0].baseline_rad,plot_summary,config['targets'],.01,train,
        method='nmf_ridge',prediction_label='NMF-Ridge',summary_std=plot_std,
        figure_note='Curves: seed 42; summary: 3 seeds, mean ± sample SD',summary_task_count=6)
    extra_figures(figures,reloaded,seeds,config,search,test)
    counts={s:sum(len(t.x) for t in development+test if t.split==s) for s in ('train','validation','test')}
    result=dict(selected=selected,counts=counts,seeds=seeds,test=summary,per_seed=dict(zip(map(str,seeds),per_seed)),
        diagnostics=diag,stability=stability,inference=timings,elapsed_seconds=perf_counter()-start)
    write_json(output/'metrics_summary.json',result)
    tracker.verify()
    write_json(output/'manifest.json',dict(schema='tum-nmf-ridge-run-v1',run=run_info,config=config,
        selection=selected,fit=fit_info,workflow=['loaded_repeat1_2','bidirectional_cv',
        'final_refit_three_seeds','saved_and_reloaded_all_models','loaded_repeat3','test_evaluated_without_retuning'],
        test_used_for_selection=False,nnls_failures=0,
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        cpu=platform.processor(),threads=threadpool_info(),sources=tracker.files,
        trials=[t.metadata for t in development+test],counts=counts,
        figure_contract=dict(evidence='test accuracy, task curves, reconstruction and stability',
            exports='PNG',curve_seed=42,summary='three seed mean and sample SD, ddof=1')))
    report=['# NMF-Ridge四角度解码评估','',f"运行时间：{run_info['started_at']}",'',
        f'受试者{config["subject"]:03d}，Task '+ '、'.join(str(r['task']) for r in config['cohort'])+'。200 ms RMS窗口，10 ms步长，输出窗口末端四维角度。',
        '重复1、2双向交叉验证；合并重复1＋2重拟合三个种子模型，保存并重载核验后加载重复3。','',
        f"窗口数：重复1 {counts['train']}，重复2 {counts['validation']}，重复3 {counts['test']}。",
        f"选定K={selected['rank']}，λ={selected['regularization']}，验证标准化RMSE={selected['score']:.6f}。",'',
        'RMS按训练试验等权均方根缩放；字典使用加权Frobenius NMF；训练与推理均用固定字典NNLS。',
        '激活与目标使用训练试验等权均值及标准差。每折独立拟合全部尺度与字典。',
        'K=2–8，种子42/2026/3407，λ=1e-4至1e4。未收敛字典从同一种子以10000次上限重试；仍未收敛则该候选无效。','',
        '## 测试结果','', '先按测试试验及动作等权汇总，再计算三个种子的均值与样本标准差（ddof=1）。','',
        '|自由度|RMSE（°）|R²|Pearson r|','|---|---:|---:|---:|']
    for name in config['targets']:
        def fmt(metric):
            value=summary[name][metric]
            return 'NA' if value['mean'] is None else f"{value['mean']:.4f} ± {value['std']:.4f}"
        report.append(f"|{name}|{fmt('rmse_deg')}|{fmt('r2')}|{fmt('pearson')}|")
    report+=['','逐种子、逐试验及自由度指标见[test_metrics.csv](test_metrics.csv)，完整诊断见[metrics_summary.json](metrics_summary.json)。','',
        '## 肌电重构与字典稳定性','']
    for seed in seeds:
        report.append(f"- 种子{seed}：开发集VAF={diag[str(seed)]['development']['vaf']['global_vaf']:.5f}，测试VAF={diag[str(seed)]['test']['vaf']['global_vaf']:.5f}。")
    for key,values in stability.items():report.append(f"- {key}：原RMS空间匹配余弦均值{values['mean']:.5f}，最小值{values['minimum']:.5f}。")
    report+=['','VAF为缩放空间的非中心化重构率。高VAF与角度回归精度分别评价。','',
        '## 图表与推理耗时','',
        '[测试汇总](figures/test_summary.png)；[协同字典](figures/synergy_dictionary.png)；[选参及VAF](figures/nmf_selection.png)；[测试激活](figures/synergy_activation.png)。',
        '六任务对照图与残差图位于figures，四行两列：左为最终模型对重复1的拟合内效果，右为重复3测试；曲线固定种子42。','']
    for seed in seeds:report.append(f"- 种子{seed}单窗RMS至预测：中位数{timings[str(seed)]['median_ms']:.4f} ms，P95 {timings[str(seed)]['p95_ms']:.4f} ms。")
    report+=['','## 数据范围与比较条件','',
        '质量位与relative_valid保留，不用于剔除有限角度。运动学标定角色见manifest中的逐试验元数据。',
        '标签使用冻结的native v002个人参考坐标，前臂输出为技术段扭转代理。数据选择来源与规则见manifest配置。',
        '离线零相位滤波与200 ms输入窗口计入实验条件；上述耗时仅为已获取窗口的计算耗时。','']
    (output/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    return dict(counts=counts,selected=selected,test=summary)


def run(config, config_path, output_override=None, check_data=False):
    validate_nmf_config(config)
    tracker=SourceTracker();tracker.register(config_path)
    for path in sorted((PROJECT/'src/motion_decoding').rglob('*.py')):tracker.register(path)
    for name in ['scripts/train_decoder.py','requirements.txt','src/visualization/emg/data.py',
                 'src/visualization/emg/plotting.py','src/task_metadata.py',
                 'src/motion_reconstruction/tum_native/emg_alignment.py',
                 'src/motion_reconstruction/tum_native/schema.py',
                 'src/motion_reconstruction/tum_native/anchored_quality.py',
                 'src/motion_reconstruction/common/emg_sync.py','src/motion_reconstruction/paths.py']:
        tracker.register(PROJECT/name)
    if check_data:
        trials=load_trials(config,['train','validation','test'],tracker);tracker.verify()
        print(json.dumps({s:sum(len(t.x) for t in trials if t.split==s) for s in ('train','validation','test')}))
        return
    root=output_root(config,output_override)
    destination,run_info=new_run(root,target=config['target']);root.mkdir(parents=True,exist_ok=True)
    print(f'Run output: {destination}',flush=True)
    with TemporaryDirectory(prefix='.nmf-run-',dir=root) as temporary:
        output=Path(temporary)/destination.name;output.mkdir()
        result=train_and_evaluate(config,output,tracker,run_info)
        publish(output,destination)
    print(json.dumps(dict(output=str(destination),**result),ensure_ascii=False))
