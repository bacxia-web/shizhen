"""Incremental local galleries. A stage membership and a photo have separate identities."""
import json
import sqlite3
from contextlib import closing

import video_io


STAGES = ('coarse', 'scout', 'dense', 'expression', 'fine', 'reviewed')
INDEX = '阶段图库.sqlite3'
PHOTOS = '阶段照片'


def read_db(folder):
    return sqlite3.connect((folder / INDEX).as_uri() + '?mode=ro', uri=True)


def counts(folder):
    totals = dict.fromkeys(STAGES, 0)
    if (folder / INDEX).is_file():
        with closing(read_db(folder)) as db:
            totals.update(db.execute('SELECT stage, count(*) FROM frames GROUP BY stage'))
    return totals


def read_page(folder, stage, offset, limit):
    if not (folder / INDEX).is_file():
        return 0, []
    with closing(read_db(folder)) as db:
        # One read snapshot for both the total and the page during a write.
        db.execute('BEGIN')
        total, = db.execute('SELECT count(*) FROM frames WHERE stage=?', (stage,)).fetchone()
        rows = db.execute('SELECT data FROM frames WHERE stage=? ORDER BY rowid LIMIT ? OFFSET ?',
                          (stage, limit, offset))
        return total, [json.loads(data) for data, in rows]


class StageArchive:
    def __init__(self, folder):
        self.directory = folder / PHOTOS
        self.directory.mkdir()
        draft = folder / (INDEX + '.part')
        with closing(sqlite3.connect(draft)) as db:
            db.execute('CREATE TABLE frames(stage TEXT NOT NULL, pts_us INTEGER NOT NULL, '
                       'data TEXT NOT NULL, UNIQUE(stage, pts_us))')
        draft.replace(folder / INDEX)
        self.db = sqlite3.connect(folder / INDEX)
        self.sizes = {}

    def append(self, stage, batch):
        if stage not in STAGES:
            raise ValueError(f'未知采样阶段 {stage}')
        rows = []
        for item in batch:
            pts = int(item['pts_us'])
            if pts not in self.sizes:
                rgb = item['rgb']
                height, width = rgb.shape[:2]
                path = self.directory / f'{pts}.jpg'
                draft = path.with_suffix('.part')
                draft.write_bytes(video_io.jpeg_bytes(rgb, qscale=4))
                draft.replace(path)
                self.sizes[pts] = (width, height)
            w, h = self.sizes[pts]
            frame = {k: v for k, v in item.items() if k != 'rgb'}
            frame.update(pts_us=pts, time=pts / 1_000_000, preview_width=w, preview_height=h,
                         file=f'{PHOTOS}/{pts}.jpg')
            rows.append((stage, pts, json.dumps(frame, ensure_ascii=False, allow_nan=False)))
        # Commit only after each referenced photo is available. Pages append in rowid order.
        before = self.db.total_changes
        with self.db:
            self.db.executemany('INSERT INTO frames(stage,pts_us,data) VALUES (?,?,?) '
                                'ON CONFLICT(stage,pts_us) DO NOTHING', rows)
        return self.db.total_changes - before

    def close(self):
        self.db.close()
