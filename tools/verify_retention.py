"""Exercise the production retention code on a private copy of a completed board recording."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import Engine


def verify(data):
    source_db = data / 'semantic.sqlite3'
    with tempfile.TemporaryDirectory(prefix='ea6530-retention-') as temp:
        work = Path(temp)
        snapshot_db = work / 'semantic.sqlite3'
        with sqlite3.connect(source_db.as_uri() + '?mode=ro', uri=True) as source:
            with sqlite3.connect(snapshot_db) as dest:
                source.backup(dest)
        store = Engine.__new__(Engine)
        store.dbfile = snapshot_db
        store.data = work
        store.media = work / 'media'
        with store.db() as db:
            run = db.execute("""SELECT r.id FROM runs r JOIN frames f ON f.run=r.id
                WHERE r.source='rtsp' AND r.state='done' GROUP BY r.id
                HAVING count(DISTINCT f.rec)>=3 ORDER BY r.started DESC LIMIT 1""").fetchone()[0]
        original = data / 'media' / run
        copied = store.media / run
        shutil.copytree(original, copied)
        segments = sorted(copied.rglob('*.mp4'))
        original_sizes = {p.relative_to(copied): p.stat().st_size for p in segments}
        with store.db() as db:
            groups = db.execute("SELECT rec,min(off),max(off) FROM frames WHERE run=? GROUP BY rec ORDER BY min(off)",(run,)).fetchall()
        # Advance the live offset to simulate a 1-hour window expiring at this boundary.
        cutoff = groups[len(groups)//2][1]
        before_jpgs = len(list(copied.rglob('*.jpg')))
        store._prune_live(run, cutoff)
        with store.db() as db:
            kept=db.execute("SELECT path,rec FROM frames WHERE run=?",(run,)).fetchall()
            integrity=list(db.execute("PRAGMA foreign_key_check"))
        after_segments=sorted(copied.rglob('*.mp4'))
        assert 0 < len(after_segments) < len(segments) and segments[-1].is_file() and not segments[0].exists()
        assert kept and all((store.media / row[k]).is_file() for row in kept for k in ('path','rec'))
        assert not integrity and len(list(copied.rglob('*.jpg'))) < before_jpgs
        assert all((original / rel).stat().st_size == n for rel,n in original_sizes.items())
        return {'run':run,'test':'accelerated source-offset expiry on independent copies; production library',
                'cutoff_offset':cutoff,'mp4_before':len(segments),'mp4_after':len(after_segments),
                'jpg_before':before_jpgs,'jpg_after':len(list(copied.rglob('*.jpg'))),
                'remaining_references_valid':True,'foreign_key_errors':0,'source_segments_unchanged':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    args=parser.parse_args()
    print(json.dumps(verify(args.data.resolve()),indent=2))
