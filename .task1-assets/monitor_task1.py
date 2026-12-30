"""Read-only progress display; never changes the frozen evaluation."""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parent / 'runs/task1-local-v1'
status = json.loads((root / 'status.json').read_text())
print('Task 1 evaluation |', datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z'))
print('Stage:', status['stage'], '| Active:', status.get('system', '—'))
print()
print(f'{"System":22} {"Saved":>9} {"Valid":>7} {"Parse":>7} {"Abstain":>8} {"Infra":>7} {"Interrupted":>12}')
total = 0
for system, label in [('browser_use', 'Browser Use'), ('agent_s2', 'Agent S2'),
                      ('webvoyager', 'WebVoyager'), ('pc03', 'InternVL')]:
    counts = Counter()
    for p in (root / 'pilot' / system).glob('*.json'):
        try:
            row = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue  # An individual record may still be being written.
        if 'status' in row:
            counts[row['status']] += 1
    saved = sum(counts.values())
    total += saved
    print(f'{label:22} {str(saved)+"/360":>9} {counts["valid"]:7} {counts["parse_error"]:7} '
          f'{counts["abstention"]:8} {counts["infrastructure_error"]:7} {counts["interrupted"]:12}')
print(f'\nTotal saved: {total}/1440 ({100*total/1440:.1f}%)')
print('Valid means a well-formed prediction, not a correct prediction.')
if 'error' in status:
    print('Stopped:', status['error'])
print('Report:', root / 'report/results.md')
