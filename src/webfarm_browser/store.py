"""Session storage: ``<home>/sessions/<id>/`` (meta.json, events.jsonl) plus a SQLite index for history."""
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT, site TEXT, mode TEXT, source TEXT,
    created_at REAL, finished_at REAL, completion INTEGER, stop_reason TEXT, steps INTEGER
)"""


class Store:
    def __init__(self, home):
        self.home = Path(home).expanduser()
        (self.home/'sessions').mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.home/'index.sqlite3', check_same_thread=False)
        self._db.execute(SCHEMA)
        self._db.commit()

    def session_dir(self, session_id):
        if not session_id.replace('-', '').isalnum():
            raise KeyError(session_id)
        return self.home/'sessions'/session_id

    def create_session(self, meta, frames=None):
        """Register a session; ``frames`` maps screenshot sequence -> absolute file path."""
        session_id = uuid.uuid4().hex[:12]
        directory = self.session_dir(session_id)
        directory.mkdir()
        meta = dict(meta, id=session_id, created_at=time.time(), frames={str(k): v for k, v in (frames or {}).items()})
        (directory/'meta.json').write_text(json.dumps(meta, indent=1))
        with self._lock:
            self._db.execute('INSERT INTO sessions (id, title, site, mode, source, created_at) VALUES (?,?,?,?,?,?)',
                             (session_id, meta.get('title'), meta.get('site'), meta.get('mode'), meta.get('source'),
                              meta['created_at']))
            self._db.commit()
        return session_id

    def append_event(self, event):
        with (self.session_dir(event['session_id'])/'events.jsonl').open('a') as handle:
            handle.write(json.dumps(event, allow_nan=False) + '\n')
        if event['type'] == 'session.finished':
            with self._lock:
                self._db.execute('UPDATE sessions SET finished_at=?, completion=?, stop_reason=?, steps=? WHERE id=?',
                                 (event['ts'], int(bool(event['completion'])), event['stop_reason'], event['steps'],
                                  event['session_id']))
                self._db.commit()

    def meta(self, session_id):
        path = self.session_dir(session_id)/'meta.json'
        if not path.exists():
            raise KeyError(session_id)
        return json.loads(path.read_text())

    def events(self, session_id):
        path = self.session_dir(session_id)/'events.jsonl'
        if not self.session_dir(session_id).exists():
            raise KeyError(session_id)
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def set_frames_dir(self, session_id, directory):
        """Live sessions: screenshots appear over time as ``<directory>/NNNN.png``."""
        path = self.session_dir(session_id)/'meta.json'
        meta = json.loads(path.read_text())
        meta['frames_dir'] = str(directory)
        path.write_text(json.dumps(meta, indent=1))

    def frame_path(self, session_id, sequence):
        """Only paths registered for the session (or inside its live frames directory) are served."""
        meta = self.meta(session_id)
        path = meta['frames'].get(str(sequence))
        if path is None and meta.get('frames_dir') and int(sequence) >= 0:
            candidate = Path(meta['frames_dir'])/f'{int(sequence):04d}.png'
            path = str(candidate) if candidate.exists() else None
        if path is None:
            raise KeyError(sequence)
        return Path(path)

    def sessions(self, query=None, limit=100):
        sql = 'SELECT id, title, site, mode, source, created_at, finished_at, completion, stop_reason, steps FROM sessions'
        args = []
        if query:
            sql += ' WHERE title LIKE ? OR site LIKE ?'
            args = [f'%{query}%', f'%{query}%']
        sql += ' ORDER BY created_at DESC LIMIT ?'
        args.append(limit)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        keys = ('id', 'title', 'site', 'mode', 'source', 'created_at', 'finished_at', 'completion', 'stop_reason', 'steps')
        out = []
        for row in rows:
            item = dict(zip(keys, row))
            item['completion'] = None if item['completion'] is None else bool(item['completion'])
            out.append(item)
        return out
