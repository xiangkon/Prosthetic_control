"""Matched-record comparisons when expanding the training action cohort."""
import csv
import numpy as np

from .evaluation import aggregate_rows


def selected_plot_trials(config,training,test):
    tasks=config.get('visualization_tasks',[t.task for t in test])
    fitting=[t for t in training if t.task in tasks]
    held=[t for t in test if t.task in tasks]
    if {t.task for t in fitting}!=set(tasks) or {t.task for t in held}!=set(tasks):
        raise ValueError('Plot tasks require paired training/test records')
    return fitting,held


def compare_reference(config,test,rows,aggregate_seeds):
    from .data import project_path
    folder=project_path(config['comparison_run'])
    tasks=config['cohort_selection']['previous_six_tasks']
    selected=[t for t in test if t.task in tasks]
    if {t.task for t in selected}!=set(tasks):
        raise ValueError('Matched reference tasks are missing from test')
    with np.load(folder/'test_predictions.npz',allow_pickle=False) as saved:
        if saved['angle_unit'].item()!='rad':raise ValueError('Reference angle unit differs')
        for trial in selected:
            mask=saved['group']==trial.key
            columns=[saved['label_names'].tolist().index(n) for n in config['targets']] if 'label_names' in saved.files else list(range(len(config['targets'])))
            np.testing.assert_array_equal(saved['q_reference_rad'][mask][:,columns],trial.y)
            np.testing.assert_array_equal(saved['t'][mask],trial.time)
            np.testing.assert_array_equal(saved['label_index'][mask],trial.label_indices)
    with (folder/'test_metrics.csv').open(encoding='utf-8-sig',newline='') as handle:
        previous=list(csv.DictReader(handle))
    for row in previous:
        for key in ('task','trial','samples'):row[key]=int(row[key])
        for key in ('rmse_deg','mae_deg','bias_deg','r2','pearson'):
            row[key]=float(row[key]) if row[key] else None
    current={};reference={}
    for seed in config['training']['seeds']:
        current[str(seed)]=aggregate_rows([r for r in rows if r['task'] in tasks and (r['seed']==seed or r['seed']=='')],
                                           config['targets'],method='cnn_lstm')
        reference[str(seed)]=aggregate_rows([r for r in previous if r['task'] in tasks and (r['seed']==str(seed) or r['seed']=='')],
                                             config['targets'],method='cnn_lstm')
    mean,std=aggregate_seeds(current,config['targets'])
    old_mean,old_std=aggregate_seeds(reference,config['targets'])
    new_rmse=float(np.mean([mean['cnn_lstm'][n]['rmse_deg'] for n in config['targets']]))
    old_rmse=float(np.mean([old_mean['cnn_lstm'][n]['rmse_deg'] for n in config['targets']]))
    return dict(tasks=tasks,trials=len(selected),windows=sum(len(t.y) for t in selected),
                reference_run=str(folder),by_seed=current,mean=mean,std=std,
                reference_by_seed=reference,reference_mean=old_mean,reference_std=old_std,
                mean_rmse_deg=new_rmse,reference_mean_rmse_deg=old_rmse,
                improvement_percent=(old_rmse-new_rmse)/old_rmse*100)
