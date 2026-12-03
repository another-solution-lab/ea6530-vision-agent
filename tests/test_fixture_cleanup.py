import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from activity_log import ActivityLog
from camera_registry import Registry
from detection_rules import compile_rule
from event_store import EventStore
from test_event_storage import sample,MP4
from tools.cleanup_commercial_fixtures import cleanup


class FixtureCleanupTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup);self.app=Path(temp.name)
        data=self.app/'data'/'events-v2';self.store=EventStore(data,None);self.reg=Registry(self.app/'private')
        self.user=self.reg.add('办公室','rtsp://192.0.2.102/live','tcp',{'codec':'h264'})
        self.owned=self.reg.add('验收回放-delivery','rtsp://192.0.2.109:18554/delivery','tcp',{'codec':'h264'})
        self.original=self.store.save_event(self.user,sample(1),MP4)
        event=sample(2);event['camera_name']='验收回放-delivery'
        self.test=self.store.save_event(self.owned,event,MP4)
        self.user_image=self.store.media_file(*self.store.detail(self.original)['image'].split('/')[-2:])
        self.test_folder=self.store.media_file(*self.store.detail(self.test)['image'].split('/')[-2:]).parent
        log=ActivityLog(data);log.record('frame',self.user,'user');log.record('frame',self.owned,'test');log.writer.close()
        self.manifest=[{'id':self.owned,'source':'delivery'}]

    def test_only_owned_events_media_and_unchanged_test_task_are_removed(self):
        text='有人停留30秒提醒我';self.reg.set_task(self.user,True,text,plan=compile_rule(text))
        physical=[{'id':self.user,'instruction':text}]
        dry=cleanup(self.app,self.manifest,physical)
        self.assertFalse(dry['applied']);self.assertTrue(self.test_folder.is_dir())
        result=cleanup(self.app,self.manifest,physical,apply=True)
        self.assertTrue(result['applied']);self.assertEqual(result['events'],1)
        self.assertEqual(result['media_removal_errors'],[])
        self.assertTrue(self.user_image.is_file());self.assertFalse(self.test_folder.exists())
        with self.store.db()as db:self.assertEqual([r[0]for r in db.execute('SELECT id FROM events')],[self.original])
        self.assertIsNone(self.reg.get(self.user)['task'])
        self.assertEqual(len(self.reg.all()),1)
        with sqlite3.connect(self.app/'data/events-v2/activity.sqlite3')as db:
            self.assertEqual(db.execute('SELECT camera FROM activity').fetchall(),[(self.user,)])
        backup=Path(result['database_backup']);self.assertTrue((backup/'event_library.sqlite3').is_file())
        with sqlite3.connect(backup/'event_library.sqlite3')as db:self.assertEqual(db.execute('SELECT count(*) FROM events').fetchone()[0],2)

    def test_changed_camera_and_changed_user_task_are_preserved(self):
        text='狗进入区域提醒我';self.reg.set_task(self.user,True,text,plan=compile_rule(text))
        with self.reg.db()as db:db.execute('UPDATE cameras SET url=? WHERE id=?',('rtsp://192.0.2.88/customer',self.owned))
        result=cleanup(self.app,self.manifest,[{'id':self.user,'instruction':'有人停留30秒提醒我'}],apply=True)
        self.assertFalse(result['applied']);self.assertEqual(result['skipped_changed_cameras'],[self.owned])
        self.assertTrue(self.test_folder.is_dir());self.assertEqual(self.reg.get(self.user)['instruction'],text)

    def test_unrecognized_user_file_aborts_before_any_deletion(self):
        note=self.test_folder/'customer-notes.txt';note.write_text('keep this')
        with self.assertRaises(ValueError):cleanup(self.app,self.manifest,[],apply=True)
        self.assertTrue(note.is_file());self.assertTrue(self.user_image.is_file())
        self.assertEqual(len(self.reg.all()),2)
        self.assertEqual(self.store.detail(self.test)['id'],self.test)
