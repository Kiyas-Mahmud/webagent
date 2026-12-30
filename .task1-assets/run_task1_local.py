"""Execute the frozen local pilot serially; stop on any failed command."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
root = repo / '.task1-assets/runs/task1-local-v1'
entry = repo / 'scripts/external_agents/task1.py'
common = ['--prepared', str(repo / 'docs/evidence/task1-assessment-prepared-v1'),
          '--config', str(repo / 'configs/eval/task1/lab_paths.json'),
          '--freeze', str(root / 'freeze.json')]
def status(stage, **extra):
    data = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
    temp = root / 'status.tmp'
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(root / 'status.json')
    print(json.dumps(data), flush=True)
with (root / 'execution.log').open('a', buffering=1) as log:
    try:
        for system in ('browser_use', 'agent_s2', 'webvoyager', 'pc03'):
            status('running', system=system)
            subprocess.run([sys.executable, str(entry), 'run', *common,
                            '--system', system, '--out', str(root / 'pilot')],
                           cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
        status('scoring')
        subprocess.run([sys.executable, str(entry), 'score', *common,
                        '--run', str(root / 'pilot'), '--out', str(root / 'report')],
                       cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = json.loads((root / 'report/results.json').read_text())
        status('finished', report_status=report['status'])
    except Exception as exc:
        status('stopped', error=str(exc))
        raise
