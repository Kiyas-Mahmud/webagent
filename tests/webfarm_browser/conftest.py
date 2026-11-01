"""WebFARM Browser tests run in .task2-assets/webfarm-env (FastAPI); skipped where it is not installed."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
collect_ignore_glob = []
if importlib.util.find_spec('fastapi') is None:
    collect_ignore_glob = ['test_*.py']
else:
    for path in (HERE, HERE.parents[1]/'src'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
