"""Read-only board directory paging and binding a picked directory at save time."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import event_storage
from event_storage import browse_directories
from event_store import EventStore


class DirectoryBrowserTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()

    def test_sorted_pages_list_only_ordinary_visible_directories_and_do_not_write(self):
        names = [f"区域 {i:03d}" for i in reversed(range(103))]
        for name in names:
            (self.base / name).mkdir()
        (self.base / ".credential").mkdir()
        (self.base / "说明.txt").write_text("fixture")
        (self.base / "目录别名").symlink_to(self.base / names[0])
        (self.base / "设备别名").symlink_to("/dev")
        mtime = self.base.stat().st_mtime_ns
        page1 = browse_directories(self.base)
        self.assertEqual(page1["path"], str(self.base))
        self.assertEqual(page1["parent"], str(self.base.parent))
        self.assertTrue(page1["selectable"])
        self.assertEqual(len(page1["directories"]), 100)
        self.assertEqual(page1["next_after"], page1["directories"][-1]["name"])
        page2 = browse_directories(self.base, after=page1["next_after"])
        self.assertEqual(page2["selection_id"], page1["selection_id"])
        self.assertIsNone(page2["next_after"])
        expected = [{"name": n, "path": str(self.base / n)} for n in sorted(names)]
        self.assertEqual(page1["directories"] + page2["directories"], expected)
        self.assertEqual(self.base.stat().st_mtime_ns, mtime)
        self.assertEqual(browse_directories(self.base / names[0])["directories"], [])

    def test_links_special_trees_missing_paths_and_bad_cursors(self):
        (self.base / "alias").symlink_to("/dev")
        (self.base / "cycle").symlink_to(self.base / "cycle")
        for path in ("/proc", "/sys/class", "//dev/fd", self.base / "alias", self.base / "alias" / "fd",
                     self.base / "cycle", self.base / ".secret", self.base / "..", "relative", self.base / "absent"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                browse_directories(path)
        self.assertFalse((self.base / "absent").exists())
        for cursor in (1, "", "x/y", ".hidden", "x\n", "a" * 256):
            with self.subTest(after=cursor), self.assertRaises(ValueError):
                browse_directories(self.base, after=cursor)
        root = browse_directories("//")
        self.assertEqual(root["path"], "/")
        self.assertIsNone(root["parent"])
        self.assertFalse(root["selectable"])
        self.assertTrue({"proc", "dev", "sys"}.isdisjoint(i["name"] for i in root["directories"]))

    def test_mount_entry_points_and_readonly_directories_can_be_browsed(self):
        # The host running the suite may not provide all standard Linux mount entry points.
        # The path policy is real; provide an ordinary directory FD for those mount names.
        (self.base / "摄像头存储").mkdir()
        open_dir = event_storage.directory
        with patch("event_storage.directory", side_effect=lambda _: open_dir(self.base)):
            for path in ("/mnt", "/media", "/run", "/run/media"):
                with self.subTest(path=path):
                    result = browse_directories(path)
                    self.assertEqual(result["directories"][0]["path"], path + "/摄像头存储")
            with patch("event_storage.os.fstatvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
                result = browse_directories("/mnt")
                self.assertFalse(result["selectable"])
                self.assertEqual(len(result["directories"]), 1)

    def test_save_revalidates_the_picked_inode_without_creating_a_vanished_directory(self):
        store = EventStore(self.base / "db", None)
        slot = self.base / "硬盘 A"
        slot.mkdir()
        picked = browse_directories(slot)
        moved = self.base / "detached"
        slot.rename(moved)
        with self.assertRaisesRegex(ValueError, "重新选择"):
            store.set_media_path(picked["path"], selection_id=picked["selection_id"])
        self.assertFalse(slot.exists())
        slot.mkdir()
        with self.assertRaisesRegex(ValueError, "重新选择"):
            store.set_media_path(str(slot), selection_id=picked["selection_id"])
        self.assertEqual(list(slot.iterdir()), [])
        self.assertEqual(store.storage_settings()["media_path"], str(store.media))
        slot.rmdir()
        slot.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "重新选择"):
            store.set_media_path(str(slot), selection_id=picked["selection_id"])
        slot.unlink()
        moved.rename(slot)
        self.assertTrue(store.set_media_path(str(slot), selection_id=picked["selection_id"])["available"])
        with self.assertRaisesRegex(ValueError, "重新选择"):
            store.set_media_path(str(slot), selection_id="outdated")
        manual = self.base / "手输" / "新建"
        self.assertEqual(store.set_media_path(str(manual))["media_path"], str(manual))
        self.assertTrue(manual.is_dir())
        alias = self.base / "手输别名"
        alias.symlink_to(manual)
        self.assertEqual(store.set_media_path(str(alias))["media_path"], str(manual))


if __name__ == "__main__":
    unittest.main()
