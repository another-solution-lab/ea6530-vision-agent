#!/usr/bin/env python3
"""Remove only this run's owned replay fixtures, with guarded media roots and DB backups."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

ROOT=Path(os.environ.get('EA_DEMO_ROOT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT))
from event_storage import bound_root,remove_uncommitted
from detection_rules import compile_rule


def connection(path):
    if not path.is_file():raise ValueError('Missing existing database: '+str(path))
    db=sqlite3.connect(path,timeout=20);db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON')
    return db


def digest(rows):
    return hashlib.sha256(json.dumps([tuple(row) for row in rows],ensure_ascii=False).encode()).hexdigest()


def cleanup(app,owned,physical,*,apply=False):
    app=Path(app).resolve();data=app/'data'/'events-v2';private=app/'private'
    specs={item['id']:item for item in owned}
    if not specs or len(specs)!=len(owned) or any(not re.fullmatch(r'cam-[a-f0-9]{16}',cid)for cid in specs):
        raise ValueError('Expected an explicit manifest of owned camera IDs')
    paths=[data/'event_library.sqlite3',private/'camera-tasks.sqlite3',data/'activity.sqlite3']
    db=connection(paths[0]);registry=connection(paths[1]);activity=connection(paths[2])
    moved=[]
    try:
        ids=[];skipped=[]
        for cid,spec in specs.items():
            row=registry.execute('SELECT * FROM cameras WHERE id=?',(cid,)).fetchone()
            if row is None:
                names=[r[0]for r in db.execute('SELECT DISTINCT camera_name FROM events WHERE camera_id=?',(cid,))]
                if all(name.startswith('验收回放-')for name in names):ids.append(cid)
                else:skipped.append(cid)
                continue
            url=urlsplit(row['url'])
            if (row['name'].startswith('验收回放-') and url.hostname=='192.0.2.109'
                and url.port==18554 and url.path.strip('/')==spec['source']):ids.append(cid)
            else:skipped.append(cid)
        if not ids:return {'applied':False,'removed_cameras':[],'skipped_changed_cameras':skipped,'events':0}
        marks=','.join('?' for _ in ids)
        rows=db.execute(f'''SELECT e.id,e.folder,r.path,r.token FROM events e
            JOIN event_media_roots r ON r.id=coalesce(e.media_root_id,
              (SELECT id FROM event_media_roots WHERE path=?))
            WHERE e.camera_id IN ({marks}) ORDER BY e.id''',(str(data/'media'/'events'),*ids)).fetchall()
        count=db.execute(f'SELECT count(*) FROM events WHERE camera_id IN ({marks})',ids).fetchone()[0]
        if len(rows)!=count:raise ValueError('An owned event has no verifiable media root')
        media_bytes=0;missing=[]
        for row in rows:
            if not re.fullmatch(r'[a-f0-9]{32}',row['folder']):raise ValueError('Unexpected event directory name')
            with bound_root(row) as fd:
                try:child=os.open(row['folder'],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
                except FileNotFoundError:missing.append(row['folder']);continue
                try:
                    entries=os.listdir(child)
                    if any(not re.fullmatch(r'event\.mp4|(?:frame|crop)-[1-9][0-9]*\.jpg',name)for name in entries):
                        raise ValueError('Owned folder contains unrecognized files; preserve it for review')
                    media_bytes+=sum(os.stat(name,dir_fd=child,follow_symlinks=False).st_size for name in entries)
                finally:os.close(child)
        result={'applied':False,'removed_cameras':ids,'skipped_changed_cameras':skipped,'events':count,
                'media_bytes':media_bytes,'missing_owned_folders':missing,'removed_physical_test_tasks':[]}
        if not apply:return result
        backup=app/'revisions'/('fixture-cleanup-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8])
        backup.mkdir(parents=True,mode=0o700)
        for source,path in zip((db,registry,activity),paths):
            target=sqlite3.connect(backup/path.name)
            try:source.backup(target)
            finally:target.close()
        result['database_backup']=str(backup)
        registry.close();activity.close()
        db.execute('ATTACH DATABASE ? AS registry',(str(paths[1]),))
        db.execute('ATTACH DATABASE ? AS audit',(str(paths[2]),))
        untouched=lambda:digest(db.execute(f'SELECT * FROM events WHERE camera_id NOT IN ({marks}) ORDER BY id',ids))
        original=untouched();before_fk={tuple(r)for r in db.execute('PRAGMA foreign_key_check')}
        try:
            for row in rows:
                if row['folder'] in missing:continue
                temporary='.commercial-discard-'+uuid4().hex
                with bound_root(row)as fd:os.rename(row['folder'],temporary,src_dir_fd=fd,dst_dir_fd=fd)
                moved.append((dict(row),temporary))
            with db:
                exists=db.execute("SELECT 1 FROM sqlite_master WHERE name='structured_parser_backup'").fetchone()
                if exists:db.execute(f'DELETE FROM structured_parser_backup WHERE event_id IN (SELECT id FROM events WHERE camera_id IN ({marks}))',ids)
                db.executemany('DELETE FROM event_media_pending WHERE folder=?',[(r['folder'],)for r in rows])
                db.execute(f'DELETE FROM events WHERE camera_id IN ({marks})',ids)
                db.execute(f'DELETE FROM registry.rule_runtime WHERE camera IN ({marks})',ids)
                db.execute(f'DELETE FROM registry.cameras WHERE id IN ({marks})',ids)
                db.execute(f'DELETE FROM audit.activity WHERE camera IN ({marks})',ids)
                for task in physical:
                    row=db.execute('SELECT instruction,task_plan FROM registry.cameras WHERE id=?',(task['id'],)).fetchone()
                    if (row and row['instruction']==task['instruction']
                        and json.loads(row['task_plan']or'{}')==compile_rule(task['instruction'])):
                        db.execute('UPDATE registry.cameras SET task=NULL,instruction=NULL,task_plan=NULL WHERE id=?',(task['id'],))
                        db.execute('DELETE FROM registry.rule_runtime WHERE camera=?',(task['id'],))
                        result['removed_physical_test_tasks'].append(task['id'])
                if untouched()!=original:raise RuntimeError('Unrelated user event data changed')
                if {tuple(r)for r in db.execute('PRAGMA foreign_key_check')}-before_fk:raise RuntimeError('New foreign-key violation')
        except BaseException:
            for row,name in reversed(moved):
                with bound_root(row)as fd:os.rename(name,row['folder'],src_dir_fd=fd,dst_dir_fd=fd)
            moved.clear();raise
        result.update(applied=True,preserved_user_events_sha256=original,media_removal_errors=[])
        for row,name in moved:
            try:
                with bound_root(row)as fd:remove_uncommitted(fd,name)
            except OSError as exc:result['media_removal_errors'].append({'event':row['id'],'error':type(exc).__name__,'quarantine':name})
        return result
    finally:
        db.close();registry.close();activity.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--app',type=Path,required=True)
    ap.add_argument('--owned',type=Path,required=True);ap.add_argument('--physical',type=Path,required=True)
    ap.add_argument('--apply',action='store_true');ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if args.apply and subprocess.run(['systemctl','is-active','--quiet','ea6530-semantic-demo']).returncode==0:
        raise RuntimeError('Stop the camera service before applying fixture cleanup')
    result=cleanup(args.app,json.loads(args.owned.read_text()),json.loads(args.physical.read_text()),apply=args.apply)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:result[key]for key in ('applied','events','media_bytes')if key in result}))


if __name__=='__main__':main()
