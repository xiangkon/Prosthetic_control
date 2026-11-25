"""Per-trial metrics, equal-trial aggregation and offline diagnostic figures."""
import csv
from pathlib import Path

import numpy as np
from src.motion_reconstruction.tum_native.schema import Q_NAMES

LABELS_ZH = ['肘屈伸', '前臂旋转／扭转代理', '腕屈伸', '腕桡尺偏']
LABEL_BY_NAME=dict(zip(Q_NAMES[3:],LABELS_ZH))


def target_labels(targets):return [LABEL_BY_NAME.get(name,name) for name in targets]


def regression_metrics(truth, prediction, target='angle'):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.ndim != 1 or prediction.shape != truth.shape or not len(truth) or not np.isfinite([truth, prediction]).all():
        raise ValueError('Metrics require paired finite vectors')
    error = prediction-truth
    centered = truth-truth.mean()
    predicted_centered = prediction-prediction.mean()
    total = float(centered@centered)
    ptotal = float(predicted_centered@predicted_centered)
    threshold = np.finfo(float).eps*max(1., float(truth@truth))
    r2 = 1-float(error@error)/total if total > threshold else None
    correlation = float(centered@predicted_centered/np.sqrt(total*ptotal)) if total > threshold and ptotal > threshold else None
    result = dict(samples=len(truth), rmse_deg=float(np.sqrt(np.mean(error**2))),
        mae_deg=float(np.mean(abs(error))), bias_deg=float(error.mean()), r2=r2, pearson=correlation,
        target_range_deg=float(np.ptp(truth)), target_std_deg=float(truth.std()))
    return {k.replace('_deg','_deg_s') if target=='velocity' else k:v for k,v in result.items()}


def validation_score(trials, model):
    # Scale is fitted only on the training trials for this candidate.
    scores = [np.sqrt(np.mean(((model.predict(t.x)-t.y)/model.y_scaler.scale)**2, axis=0)) for t in trials]
    if not scores:
        raise ValueError('No validation trials')
    per_angle = np.mean(scores, axis=0)
    return float(per_angle.mean()), per_angle.tolist()


def metric_rows(trials, prediction_by_trial, baseline_rad, targets, target='angle',method='ridge'):
    rows = []
    for trial in trials:
        truth = np.rad2deg(trial.y)
        baseline = np.broadcast_to(np.rad2deg(baseline_rad), truth.shape)
        ridge = np.rad2deg(prediction_by_trial[trial.key])
        for method_name, prediction in [(method, ridge), ('zero_baseline' if target=='velocity' else 'mean_baseline', baseline)]:
            for column, name in enumerate(targets):
                rows.append(dict(method=method_name, subject=trial.subject, task=trial.task, trial=trial.trial,
                    repeat=trial.repeat, split=trial.split, angle=name,
                    **regression_metrics(truth[:, column], prediction[:, column],target)))
    return rows


def aggregate_rows(rows, targets, target='angle',method='ridge'):
    result = {}
    metrics = ['rmse_deg', 'mae_deg', 'bias_deg', 'r2', 'pearson']
    if target=='velocity': metrics=[k.replace('_deg','_deg_s') for k in metrics]
    for method in (method, 'zero_baseline' if target=='velocity' else 'mean_baseline'):
        result[method] = {}
        for angle in targets:
            subset = [r for r in rows if r['method'] == method and r['angle'] == angle]
            tasks = sorted({r['task'] for r in subset})
            values = dict(trials=len(subset), tasks=len(tasks), windows=sum(r['samples'] for r in subset))
            for metric in metrics:
                # Average within task, then across tasks. One held-out trial per task in this study.
                task_means = []
                for task in tasks:
                    valid = [r[metric] for r in subset if r['task'] == task and r[metric] is not None]
                    if valid:
                        task_means.append(float(np.mean(valid)))
                values[metric] = float(np.mean(task_means)) if task_means else None
                values[metric+'_defined_trials'] = sum(r[metric] is not None for r in subset)
            result[method][angle] = values
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figures(directory, trials, prediction_by_trial, baseline_rad, summary, targets, step_s, training_trials,
                 target='angle',method='ridge',prediction_label='Ridge',summary_std=None,figure_note='',summary_task_count=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.emg.plotting import configure_fonts
    configure_fonts()
    velocity = target == 'velocity'
    unit, quantity = ('°/s','角速度') if velocity else ('°','角度')
    baseline_label = '零速度基线' if velocity else '训练均值基线'
    metric_key = 'rmse_deg_s' if velocity else 'rmse_deg'
    curve_kind = 'velocity' if velocity else 'angles'
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    training = {(t.subject, t.task): t for t in training_trials}
    if len(training) != len(training_trials) or set(training) != {(t.subject,t.task) for t in trials}:
        raise ValueError('Figures require one paired training/test trial per subject and task')
    for trial in trials:
        pair = (training[(trial.subject, trial.task)], trial)
        for kind in (curve_kind, 'residuals'):
            figure, axes = plt.subplots(len(targets), 2, figsize=(16, max(3,2.5*len(targets))), squeeze=False, sharex='col', sharey='row', layout='constrained')
            for side, record in enumerate(pair):
                truth = np.rad2deg(record.y)
                prediction = np.rad2deg(prediction_by_trial[record.key])
                cuts = np.r_[0, np.flatnonzero(np.diff(record.time_relative) > step_s*1.5)+1, len(record.time)]
                for column in range(len(targets)):
                    axis = axes[column, side]
                    for group, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
                        time = record.time_relative[start:stop]
                        reference, decoded = truth[start:stop,column], prediction[start:stop,column]
                        if kind == curve_kind:
                            axis.plot(time, reference, color='#287b8e', lw=1.3, label='v002参考标签' if group == 0 else None)
                            axis.plot(time, decoded, color='#cc713d', lw=1.1, label=prediction_label+'预测' if group == 0 else None)
                        else:
                            axis.plot(time, decoded-reference, color='#cc713d', lw=1., label=prediction_label+'残差' if group == 0 else None)
                            axis.plot(time, np.rad2deg(baseline_rad[column])-reference, color='#879aa2', ls='--', lw=.8,
                                      label=baseline_label+'残差' if group == 0 else None)
                    if kind == curve_kind:
                        axis.axhline(np.rad2deg(baseline_rad[column]), color='#888888', ls='--', lw=.9, label=baseline_label)
                        metrics = regression_metrics(truth[:,column], prediction[:,column],target)
                        r2 = '不可定义' if metrics['r2'] is None else f"{metrics['r2']:.3f}"
                        pearson = '不可定义' if metrics['pearson'] is None else f"{metrics['pearson']:.3f}"
                        axis.text(.02, .97, f"RMSE = {metrics[metric_key]:.2f} {unit}\nR² = {r2}\nPearson r = {pearson}",
                                  transform=axis.transAxes, ha='left', va='top', fontsize=9,
                                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#cccccc', alpha=.88))
                    else:
                        axis.axhline(0, color='#555555', lw=.7)
                    if side == 0:
                        axis.set_ylabel(target_labels(targets)[column]+ (f'\n{quantity}（{unit}）' if kind == curve_kind else f'\n预测−参考（{unit}）'))
                    axis.grid(alpha=.18)
                axes[0,side].set_title(('训练重复1（拟合内）' if side == 0 else '测试重复3（留出）')+f' · trial_{record.trial:03d}')
                axes[0,side].legend(ncol=3 if kind == curve_kind else 2, fontsize=8,
                                    loc='upper right' if kind == curve_kind else 'best')
                axes[-1,side].set_xlabel('肌电记录起点相对时间（s）；缺口处不连线')
            figure.suptitle(f'受试者{trial.subject:03d} · Task {trial.task} · {trial.description}\n'
                           '同一最终模型：重复1＋2拟合；左列拟合内、右列测试'+(' · '+figure_note if figure_note else ''), fontsize=12)
            figure.savefig(directory/f'trial_{trial.trial:03d}_{kind}.png', dpi=160)
            plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    positions = np.arange(len(targets))
    for offset, method_name, label, color in [(-.18, method, prediction_label, '#cc713d'), (.18, 'zero_baseline' if velocity else 'mean_baseline', baseline_label, '#879aa2')]:
        for axis, metric in zip(axes, [metric_key, 'r2', 'pearson']):
            values = [summary[method_name][name][metric] for name in targets]
            errors = None if summary_std is None else [summary_std[method_name][name][metric] or 0. for name in targets]
            axis.bar(positions+offset, [np.nan if v is None else v for v in values], width=.36, color=color, label=label,
                     yerr=errors,capsize=3 if errors is not None else 0)
    for axis, title in zip(axes, [f'逐试验／动作等权RMSE（{unit}）', '逐试验／动作等权标准R²', '逐试验／动作等权Pearson r']):
        axis.set_xticks(positions, target_labels(targets))
        axis.set_title(title)
        axis.axhline(0, color='#555555', lw=.7)
        axis.grid(axis='y', alpha=.18)
        axis.legend()
    axes[2].text(.02,.02,'常量基线的Pearson不可定义，不填0',transform=axes[2].transAxes,fontsize=9,color='#666666')
    subject = trials[0].subject
    figure.suptitle(f'受试者{subject:03d} · {summary_task_count or len({t.task for t in trials})}类动作 · 第3次重复测试'+
                   ('\n'+figure_note if figure_note else '；误差针对重建标签'))
    figure.savefig(directory/'test_summary.png', dpi=160)
    plt.close(figure)
