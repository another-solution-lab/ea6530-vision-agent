"""Selectable event evidence storage, using temporary roots and the real event index."""

from concurrent.futures import ThreadPoolExecutor
import errno
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import event_storage
from event_store import EventStore


MP4 = b"\0\0\0\x14ftypisom\0\0\0\0isom"
VECTOR = np.ones(512, dtype="<f4")


def sample(t, kind="rtsp"):
    return dict(
        event_type="motion", source_kind=kind, state="recorded", reason="motion", thresholds={}, scores={},
        camera_name="入口", start=t, end=t, peak=t, start_offset=t, end_offset=t, peak_offset=t,
        evidence=[dict(timestamp=t, offset=t, vector=VECTOR, scores={}, jpeg=b"frame", model_crop=b"crop")],
        alerts=[dict(time=t, type="parcel")],
    )


class EventStorageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.data, self.other = self.base / "index", self.base / "硬盘 素材" / "events"
        self.store = self.open_store()

    def open_store(self):
        return EventStore(self.data, SimpleNamespace(text=lambda _: VECTOR))

    def resolve(self, url, store=None):
        return (store or self.store).media_file(*url.split("/")[-2:])

    def test_legacy_and_switched_roots_survive_restart_with_stable_urls(self):
        legacy = self.store.save_event("cam", sample(10), MP4)
        old = self.store.detail(legacy)
        old_path = self.resolve(old["image"])
        # Recreate the pre-settings database shape. Existing material stays in place.
        with self.store.db() as db:
            db.execute("ALTER TABLE events DROP COLUMN media_root_id")
            db.execute("DROP TABLE event_media_pending")
            db.execute("DROP TABLE event_media_settings")
            db.execute("DROP TABLE event_media_roots")
        self.store = self.open_store()
        prior = self.store.storage_settings()
        self.assertTrue(prior["available"])
        current = self.store.set_media_path(str(self.other))
        self.assertEqual(current["media_path"], str(self.other))
        self.assertGreaterEqual(current["total_bytes"], current["available_bytes"])
        new = self.store.save_event("cam", sample(20), MP4)
        restarted = self.open_store()
        self.assertEqual(restarted.storage_settings()["media_path"], str(self.other))
        self.assertEqual(restarted.detail(legacy)["image"], old["image"])
        self.assertEqual(self.resolve(old["image"], restarted), old_path)
        self.assertEqual(old_path.read_bytes(), b"frame")
        detail = restarted.detail(new)
        for url, contents in [(detail["video"], MP4), (detail["image"], b"frame"),
                              (detail["evidence"][0]["model_image"], b"crop")]:
            file = self.resolve(url, restarted)
            self.assertEqual(file.parent.parent, self.other)
            self.assertEqual(file.read_bytes(), contents)
        hits = restarted.search(text="入口")["hits"]
        self.assertEqual({e["id"] for e in hits}, {legacy, new})
        self.assertTrue(all(self.resolve(e["matched_image"], restarted).read_bytes() == b"crop" for e in hits))
        self.assertEqual({a["event_id"] for a in restarted.list_alerts()}, {legacy, new})
        self.assertEqual(restarted.save_event("cam", sample(10), MP4), legacy)
        self.assertEqual(len([p for p in self.other.iterdir() if p.is_dir()]), 1)
        self.assertTrue((self.data / "event_library.sqlite3").is_file())

    def test_missing_mount_never_creates_media_on_replacement_and_space_is_checked_on_target(self):
        self.store.set_media_path(self.other)
        event = self.store.detail(self.store.save_event("c", sample(1), MP4))
        original = self.base / "detached"
        self.other.rename(original)
        self.other.mkdir()
        restarted = self.open_store()
        self.assertFalse(restarted.storage_settings()["available"])
        self.assertIsNone(restarted.storage_settings()["available_bytes"])
        with self.assertRaises(ValueError):
            restarted.set_media_path(self.other)
        with self.assertRaises(event_storage.MediaStorageError) as failed:
            restarted.save_event("c", sample(2), MP4)
        self.assertEqual(failed.exception.errno, errno.ENODEV)
        with self.assertRaises(FileNotFoundError):
            self.resolve(event["video"], restarted)
        self.assertEqual(list(self.other.iterdir()), [])
        self.other.rmdir()
        original.rename(self.other)
        self.assertEqual(self.resolve(event["video"], restarted).read_bytes(), MP4)
        actual_statvfs = os.fstatvfs
        def low_on_selected_only(fd):
            if os.fstat(fd).st_ino == self.other.stat().st_ino:
                return SimpleNamespace(f_bavail=1, f_frsize=4096, f_blocks=200000, f_flag=0)
            return actual_statvfs(fd)
        with patch("event_storage.os.fstatvfs", side_effect=low_on_selected_only):
            self.assertEqual(restarted.set_media_path(self.other)["available_bytes"], 4096)
            with self.assertRaises(event_storage.MediaStorageError) as full:
                restarted.save_event("c", sample(3), MP4)
            self.assertEqual(full.exception.errno, errno.ENOSPC)
            self.assertFalse(restarted.storage_settings()["available"])
        self.assertEqual(len(restarted.list_events()), 1)

    def test_restricts_access_to_known_files_and_rejects_links_or_traversal(self):
        eid = self.store.save_event("c", sample(1), MP4)
        frame = self.resolve(self.store.detail(eid)["image"])
        folder = frame.parent
        (folder / "private.jpg").write_bytes(b"unregistered")
        for name in ("private.jpg", "../event_library.sqlite3", str(folder), "frame-1.jpg/foo"):
            with self.assertRaises(FileNotFoundError):
                self.store.open_media_file(folder.name, name)
        with self.assertRaises(FileNotFoundError):
            self.store.media_file("../" + folder.name, "event.mp4")
        sample_id = self.store.save_event("sample", sample(2, kind="sample"), MP4)
        with self.store.db() as db:
            hidden = db.execute("SELECT folder FROM events WHERE id=?", (sample_id,)).fetchone()[0]
        self.assertFalse(self.store.visible_folder(hidden))
        with self.assertRaises(FileNotFoundError):
            self.store.media_file(hidden, "event.mp4")
        frame.unlink()
        frame.symlink_to(self.store.dbfile)
        with self.assertRaises(FileNotFoundError):
            self.store.open_media_file(folder.name, frame.name)
        frame.unlink()
        os.link(self.store.dbfile, frame)
        with self.assertRaises(FileNotFoundError):
            self.store.open_media_file(folder.name, frame.name)
        for invalid in ("", "relative/folder", "/foo/../bar", self.store.dbfile):
            with self.assertRaises(ValueError):
                self.store.set_media_path(invalid)
        self.assertEqual(self.store.storage_settings()["media_path"], str(self.store.media))

    def test_settings_change_during_save_pins_each_event_to_one_root(self):
        entered, resume = threading.Event(), threading.Event()
        real_write = event_storage.EventStage.write
        def delayed(stage, name, source):
            real_write(stage, name, source)
            if name == "event.mp4":
                entered.set()
                if not resume.wait(5):
                    raise AssertionError("writer was not resumed")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with patch.object(event_storage.EventStage, "write", delayed):
                first = pool.submit(self.store.save_event, "c", sample(1), MP4)
                try:
                    self.assertTrue(entered.wait(5))
                    peer = self.open_store()
                    peer.set_media_path(self.other)
                finally:
                    resume.set()
                older = peer.detail(first.result(timeout=5))
            newer = peer.detail(peer.save_event("c", sample(2), MP4))
        for event, root in [(older, self.store.media), (newer, self.other)]:
            urls = (event["video"], event["image"], event["evidence"][0]["model_image"])
            self.assertTrue(all(self.resolve(url).parent.parent == root for url in urls))

    def test_low_space_default_still_opens_old_media_and_accepts_another_directory(self):
        image = self.store.detail(self.store.save_event("c", sample(1), MP4))["image"]
        with self.store.db() as db:
            db.execute("ALTER TABLE events DROP COLUMN media_root_id")
            db.execute("DROP TABLE event_media_pending")
            db.execute("DROP TABLE event_media_settings")
            db.execute("DROP TABLE event_media_roots")
        real_stat = os.fstatvfs
        def low_default(fd):
            if os.fstat(fd).st_ino == self.store.media.stat().st_ino:
                return SimpleNamespace(f_bavail=2, f_frsize=4096, f_blocks=1000, f_flag=0)
            return real_stat(fd)
        with patch("event_storage.os.fstatvfs", side_effect=low_default):
            migrated = self.open_store()
            status = migrated.storage_settings()
            self.assertFalse(status["available"])
            self.assertEqual((status["available_bytes"], status["total_bytes"]), (8192, 4096000))
            self.assertEqual(self.resolve(image, migrated).read_bytes(), b"frame")
            self.assertTrue(migrated.set_media_path(self.other)["available"])
            migrated.save_event("c", sample(2), MP4)

    def test_volume_replaced_during_write_never_redirects_files_to_underlying_directory(self):
        self.store.set_media_path(self.other)
        detached = self.base / "detached"
        real_write = event_storage.EventStage.write
        def switch_volume(stage, name, data):
            if name == "event.mp4":
                self.other.rename(detached)
                self.other.mkdir()
            real_write(stage, name, data)
        with patch.object(event_storage.EventStage, "write", switch_volume):
            eid = self.store.save_event("c", sample(1), MP4)
        self.assertEqual(list(self.other.iterdir()), [])
        image = self.store.detail(eid)["image"]
        with self.assertRaises(FileNotFoundError):
            self.resolve(image)
        self.other.rmdir()
        detached.rename(self.other)
        self.assertEqual(self.resolve(image).read_bytes(), b"frame")

    def test_failure_after_rename_and_process_crash_leave_no_partial_event(self):
        self.store.set_media_path(self.other)
        def fail_after_publish(stage):
            real_publish(stage)
            raise OSError(errno.EIO, "injected failure")
        real_publish = event_storage.EventStage.publish
        with patch.object(event_storage.EventStage, "publish", fail_after_publish):
            with self.assertRaises(event_storage.MediaStorageError):
                self.store.save_event("c", sample(1), MP4)
        self.assertEqual(self.store.list_events(), [])
        self.assertFalse(any(p.is_dir() for p in self.other.iterdir()))
        # Kill only this isolated child after its rename and before SQLite commit.
        script = """import os,sys,event_storage
from test_event_storage import EventStore,MP4,sample
real=event_storage.EventStage.publish
def crash(stage):
    real(stage)
    os._exit(74)
event_storage.EventStage.publish=crash
EventStore(sys.argv[1],None).save_event("c",sample(2),MP4)
"""
        tests = Path(__file__).resolve().parent
        result = subprocess.run([sys.executable, "-c", script, str(self.data)], cwd=tests.parent,
                                env=dict(os.environ, PYTHONPATH=str(tests)), timeout=10)
        self.assertEqual(result.returncode, 74)
        self.assertTrue(any(p.is_dir() for p in self.other.iterdir()))
        restarted = self.open_store()
        self.assertEqual(restarted.list_events(), [])
        self.assertFalse(any(p.is_dir() for p in self.other.iterdir()))
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM event_media_pending").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
