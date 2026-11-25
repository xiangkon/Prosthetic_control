"""Shared timestamped run directories for all motion decoders."""
from datetime import datetime,timedelta,timezone
from pathlib import Path

RUN_TIMEZONE=timezone(timedelta(hours=8))


def new_run(output_root,now=None,target='angle'):
    root=Path(output_root).resolve()
    started=datetime.now(RUN_TIMEZONE) if now is None else now
    if started.tzinfo is None:raise ValueError('Run start time must include a timezone')
    started=started.astimezone(RUN_TIMEZONE)
    if target not in ('angle','velocity'):raise ValueError('Unsupported run target')
    stamp=target+'_'+started.strftime('%Y%m%d_%H%M%S')
    destination=root/stamp
    number=1
    while destination.exists():
        destination=root/f'{stamp}_{number:03d}'
        number+=1
    return destination,dict(run_id=destination.name,target=target,started_at=started.isoformat(),timezone='Asia/Shanghai',
                            output_root=str(root),output_dir=str(destination))
