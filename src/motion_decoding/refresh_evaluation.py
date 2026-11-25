"""Refresh saved-run metrics and figures from frozen predictions; never fit models."""
import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .data import SourceTracker, load_trials, project_path
from .evaluation import target_labels, metric_rows, aggregate_rows, write_csv, save_figures
from .models.ridge import RidgeDecoder
from .neural_pipeline import aggregate_seeds, load_models, predict_trials
from src.motion_reconstruction.paths import PROJECT
from src.motion_reconstruction.tum_native.schema import sha256, write_json

ROOT=PROJECT/'outputs/TUM/motion_decoding'
BEGIN='<!-- pearson-evaluation:begin -->'
END='<!-- pearson-evaluation:end -->'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def saved_trials(archive, manifest, tracker):
    config=manifest['config'];velocity=config['target']=='velocity'
    prefix,suffix=('dq','rad_s') if velocity else ('q','rad')
    unit_key,unit=('velocity_unit','rad/s') if velocity else ('angle_unit','rad')
    if archive[unit_key].item()!=unit or archive['label_names'].tolist()!=config['targets']:
        raise ValueError('Saved prediction units/target order differ from run config')
    truth=archive[f'{prefix}_reference_{suffix}'].copy()
    # Preserve float32 neural predictions through the original rad->deg step;
    # converting them early would change historical rounding and error scores.
    predictions=archive[f'{prefix}_prediction_{suffix}'].copy()
    baseline=archive[f'{prefix}_baseline_{suffix}'].astype(float)
    if baseline.shape!=truth.shape or not np.array_equal(baseline,np.broadcast_to(baseline[0],truth.shape)):
        raise ValueError('Saved baseline is not a constant vector')
    if velocity and np.any(baseline):raise ValueError('Velocity baseline must be zero')
    metadata={m['key']:m for m in manifest['trial_metadata'] if m['split']=='test'}
    groups=archive['group'].astype(str)
    records=[]
    for key in dict.fromkeys(groups.tolist()):
        meta=metadata[key];use=groups==key
        source=project_path(meta['input']);tracker.register(source)
        with np.load(source,allow_pickle=False) as z:origin=float(z['t'][0])
        time=archive['t'][use]
        records.append(SimpleNamespace(key=key,subject=meta['subject'],task=meta['task'],trial=meta['trial'],
            repeat=3,split='test',description=meta['description'],y=truth[use],time=time,
            time_relative=time-origin))
    return records,predictions,baseline[0],groups


def check_old_metrics(path, rows):
    """Require existing scores to remain identical within serialization precision."""
    if not path.exists():return
    with path.open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
    key=lambda r:(str(r.get('seed','')),r['method'],int(r['trial']),r['angle'])
    current={key(r):r for r in rows}
    for r in old:
        other=current[key(r)]
        for name,value in r.items():
            if name in ('pearson','r2') or name.startswith(('rmse_','mae_','bias_')):
                if value and (other[name] is None or not np.isclose(float(value),other[name],rtol=1e-10,atol=1e-10)):
                    raise ValueError(f'Historical metric changed: {key(r)} {name}')


def report_section(summary, config, neural):
    mean=summary['mean'] if neural else summary['test']
    std=summary.get('std')
    method=config['model']
    lines=[BEGIN,'## Pearson相关系数','',
        'Pearson r衡量预测与参考的同向／反向变化，范围−1至1；不取绝对值，不等同于R²。先按测试记录、自由度计算，再按动作等权汇总；CNN-LSTM再对三个种子报告均值与样本标准差。常量参考或常量预测的相关系数不可定义，留空且不填0。',
        '', '|自由度|Pearson r|','|---|---:|']
    for label,name in zip(target_labels(config['targets']),config['targets']):
        value=mean[method][name]['pearson']
        text='不可定义' if value is None else f'{value:.4f}'
        if value is not None and std is not None and std[method][name]['pearson'] is not None:
            text+=f' ± {std[method][name]["pearson"]:.4f}'
        lines.append(f'|{label}|{text}|')
    lines+=['','对照图的每个子图标注本记录、本自由度的RMSE、R²和Pearson r；左列为最终模型的重复1拟合内效果，右列为重复3测试。测试汇总图包含RMSE、R²和Pearson三个面板。',
        '', '本节和图表使用已保存的测试预测；模型、测试预测、训练选参记录及原训练／验证协议保持原样。',END]
    return '\n'.join(lines)


def refresh_run(directory, check_only=False):
    directory=Path(directory).resolve()
    if not directory.is_relative_to(ROOT.resolve()):raise ValueError('Run must be under motion_decoding output root')
    manifest=read_json(directory/'manifest.json');config=manifest['config']
    neural=config['model']=='cnn_lstm';method=config['model'];target=config['target']
    if method not in ('ridge','cnn_lstm'):raise ValueError('Unsupported saved model family')
    protected=[directory/('model.pt' if neural else 'model.npz'),directory/'test_predictions.npz',directory/'validation_search.csv']
    frozen={str(p):sha256(p) for p in protected}
    for p in protected:
        expected=manifest.get('outputs',{}).get(p.name)
        if expected is not None and expected!=frozen[str(p)]:raise ValueError(f'Frozen artifact hash changed: {p}')
    tracker=SourceTracker()
    with np.load(directory/'test_predictions.npz',allow_pickle=False) as z:
        trials,predictions,baseline,groups=saved_trials(z,manifest,tracker)
        seeds=z['seeds'].tolist() if neural else []
    summary=read_json(directory/'metrics_summary.json')
    rows=[];by_seed={}
    if neural:
        for i,seed in enumerate(seeds):
            pred={t.key:predictions[i,groups==t.key] for t in trials}
            scores=metric_rows(trials,pred,baseline,config['targets'],target,method)
            by_seed[str(seed)]=aggregate_rows(scores,config['targets'],target,method)
            rows.extend(dict(seed=seed,**r) for r in scores if r['method']==method)
        rows.extend(dict(seed='',**r) for r in scores if r['method']!=method)
        summary.update(by_seed=by_seed)
        summary['mean'],summary['std']=aggregate_seeds(by_seed,config['targets'],target)
        representative=summary.get('representative_seed',42)
        shown={t.key:predictions[seeds.index(representative),groups==t.key] for t in trials}
    else:
        shown={t.key:predictions[groups==t.key] for t in trials}
        rows=metric_rows(trials,shown,baseline,config['targets'],target,method)
        summary['test']=aggregate_rows(rows,config['targets'],target,method)
    check_old_metrics(directory/'test_metrics.csv',rows)
    tasks=config.get('visualization_tasks',[r['task'] for r in config['cohort'] if r.get('test') is not None])
    plot_config=json.loads(json.dumps(config))
    # Legacy single-direction training stays historical; this flag only lets the
    # current read-only loader validate the same fixed trial records.
    plot_config.setdefault('selection_strategy','bidirectional_repeat_cv')
    plot_config['cohort']=[r for r in config['cohort'] if r['task'] in tasks]
    training=load_trials(plot_config,['train'],tracker,config.get('input_representation','waveform') if neural else 'features')
    original_sources=manifest.get('source_files',{})
    for path,observed in tracker.files.items():
        expected=original_sources.get(path)
        if expected is not None and expected['sha256']!=observed['sha256']:
            raise ValueError(f'Training plot source differs from historical run: {path}')
    if neural:
        import torch
        torch.set_num_threads(1)
        models,_=load_models(protected[0],'cpu')
        shown.update(predict_trials(models[representative],training,config['training']['batch_size'],torch.device('cpu')))
    else:
        model=RidgeDecoder.load(protected[0])
        shown.update({t.key:model.predict(t.x) for t in training})
    if check_only:
        tracker.verify()
        return dict(run=str(directory),model=method,target=target,test_trials=len(trials),checked=True)
    with TemporaryDirectory(prefix='.evaluation-',dir=directory.parent) as temporary:
        stage=Path(temporary)
        write_csv(stage/'test_metrics.csv',rows)
        write_json(stage/'metrics_summary.json',summary)
        save_figures(stage/'figures',[t for t in trials if t.task in tasks],shown,baseline,
            summary['mean'] if neural else summary['test'],config['targets'],config['step_ms']/1000,training,
            target=target,method=method,prediction_label='CNN-LSTM' if neural else 'Ridge',
            summary_std=summary.get('std') if neural else None,
            figure_note=f'曲线seed{representative}；汇总{len(trials)}动作3种子均值±标准差' if neural else '',
            summary_task_count=len(trials))
        report=(directory/'REPORT.md').read_text(encoding='utf-8')
        section=report_section(summary,config,neural)
        if BEGIN in report:
            start=report.index(BEGIN);end=report.index(END,start)+len(END)
            report=report[:start]+section+report[end:]
        else:report=report.rstrip()+'\n\n'+section+'\n'
        (stage/'REPORT.md').write_text(report,encoding='utf-8')
        tracker.verify()
        if frozen!={str(p):sha256(p) for p in protected}:raise ValueError('Frozen artifacts changed during refresh')
        updated=[p.relative_to(stage) for p in stage.rglob('*') if p.is_file()]
        for relative in updated:
            destination=directory/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            (stage/relative).replace(destination)
        manifest['evaluation_refresh']=dict(updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            metrics=['rmse','r2','pearson'],test_predictions_reused=True,retrained=False,
            training_plot_prediction='saved frozen model inference',historical_protocol_preserved=True,
            frozen_artifacts_sha256=frozen,inputs=tracker.files,implementation_sha256=sha256(Path(__file__)),
            evaluation_implementation_sha256=sha256(PROJECT/'src/motion_decoding/evaluation.py'))
        manifest['outputs']={p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file() and p.name!='manifest.json'}
        write_json(directory/'manifest.json',manifest)
    if frozen!={str(p):sha256(p) for p in protected}:raise ValueError('Frozen artifacts changed')
    return dict(run=str(directory),model=method,target=target,test_trials=len(trials),updated=len(updated))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+')
    parser.add_argument('--subject',type=int,default=1)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    runs=args.runs
    if runs is None:
        runs=[]
        for path in sorted(ROOT.glob('**/manifest.json')):
            config=read_json(path).get('config',{})
            if config.get('subject')==args.subject and config.get('model') in ('ridge','cnn_lstm'):
                runs.append(path.parent)
    for run in runs:print(json.dumps(refresh_run(run,args.check_only),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
