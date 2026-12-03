"""Board storage acceptance test. Uses only the bundled sample media and directories dedicated to the test.

Stage this script inside a fresh /tmp/ea-storage-qa-* directory alongside app/ (the
running candidate's Python modules), legacy_event_store.py (the previous version)
and fixtures/{delivery.mp4,query-independent-parcel.jpg} from the demo repository.
Create an empty volume/ directory beside this script. Pass a new data path under
/dev/shm/ea-storage-qa-*/ so that the initial storage and new destination use different
filesystems. An ephemeral loopback-only HTTP port is selected on both server starts.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "app"))


class NoInference:
    backend = "controlled-storage-fixture"

    def image(self, *_):
        raise AssertionError("unexpected image inference")

    def text(self, *_):
        raise AssertionError("unexpected text inference")


def save(store, seq):
    import numpy as np
    start = 1795000000 + seq * 10
    jpg = (HERE / "fixtures/query-independent-parcel.jpg").read_bytes()
    vector = np.eye(1, 512, k=seq, dtype=np.float32).flatten()
    event = dict(
        event_type="motion", source_kind="validation", reason="controlled storage verification",
        state="confirmed", start=start, end=start+1, peak=start, start_offset=0, end_offset=1,
        peak_offset=0, scores={}, thresholds={}, camera_name="存储验收", evidence=[
            dict(jpeg=jpg, timestamp=start, offset=0, scores={}, vector=vector)
        ],
    )
    return store.save_event("isolated-storage-camera", event, HERE / "fixtures/delivery.mp4")


def worker(args):
    import event_workbench
    from server import Server, Handler
    event_workbench.ClipBackend = NoInference
    if args.legacy:
        spec = importlib.util.spec_from_file_location("old_board_store", HERE / "legacy_event_store.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(save(module.EventStore(args.data, NoInference()), 1), flush=True)
        return
    web = Server(("127.0.0.1", args.port), Handler)
    web.engine = event_workbench.Workbench(args.data, HERE / "private")
    thread = threading.Thread(target=web.serve_forever)
    thread.start()
    try:
        print(json.dumps({"port":web.server_port, "pid":os.getpid()}), flush=True)
        for line in sys.stdin:
            if line.strip() == "quit":
                break
            try:
                response = {"event_id": save(web.engine.store, int(line))}
            except (OSError,ValueError) as error:
                response = {"saved":False,"error_type":type(error).__name__}
            print(json.dumps(response), flush=True)
    finally:
        web.shutdown()
        thread.join()
        web.engine.close()
        web.server_close()


def get(base, path, payload=None, headers=None):
    opts = dict(headers or {})
    if payload is not None:
        opts.update({"X-Demo":"1", "Content-Type":"application/json"})
    req = Request(base + path, data=None if payload is None else json.dumps(payload).encode(), headers=opts)
    try:
        response = urlopen(req, timeout=12)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read(), response.headers


def fetch(base, path, payload=None, status=200):
    code, body, _ = get(base,path,payload)
    obj = json.loads(body)
    assert code == status, (path,code,obj)
    return obj


def volume(path):
    st = os.statvfs(path)
    fs = subprocess.check_output(["stat","-f","-c","%T",str(path)],text=True).strip()
    return dict(filesystem=fs, device=os.stat(path).st_dev, total=st.f_blocks*st.f_frsize, available=st.f_bavail*st.f_frsize)


def capacity(base, target):
    before = volume(target)
    obj = fetch(base,"/api/settings")["storage"]
    after = volume(target)
    assert Path(obj["media_path"]) == target, (obj,target)
    assert obj["available"] is True and obj["total_bytes"] == after["total"], (obj,after)
    # No other disks are involved. ext4 may receive unrelated writes from the running production app.
    tolerance = 1048576
    assert min(before["available"],after["available"])-tolerance <= obj["available_bytes"] <= max(before["available"],after["available"])+tolerance, (before,obj,after)
    return dict(configured=str(target),api_available_bytes=obj["available_bytes"],api_total_bytes=obj["total_bytes"],before=before,after=after)


def check_event(base, eid, target):
    from PIL import Image
    import io
    detail = fetch(base,"/api/event/" + str(eid))
    peek, image, image_headers = get(base, detail["image"])
    rc, part, hdr = get(base, detail["video"],headers={"Range":"bytes=32-127"})
    fixtures = HERE/"fixtures"
    video = (fixtures/"delivery.mp4").read_bytes()
    jpg = (fixtures/"query-independent-parcel.jpg").read_bytes()
    assert peek == 200 and image == jpg and image_headers.get_content_type() == "image/jpeg"
    with Image.open(io.BytesIO(image)) as parsed:
        parsed.load()
        dims=list(parsed.size)
    assert rc == 206 and part == video[32:128] and hdr.get("Content-Range") == f"bytes 32-127/{len(video)}" and hdr.get_content_type() == "video/mp4"
    folder = Path(detail["image"]).parent.name
    paths = [p for p in target.rglob(folder) if p.is_dir()]
    assert len(paths)==1, (paths,target)
    actual=paths[0]
    assert (actual/"event.mp4").read_bytes() == video and (actual/Path(detail["image"]).name).read_bytes() == jpg
    return dict(id=eid,folder=str(actual), public_image=detail["image"],public_video=detail["video"],image_http=peek,video_http=rc,content_range=hdr.get("Content-Range"),jpeg_size=dims,sha256_jpeg=hashlib.sha256(image).hexdigest(),sha256_mp4=hashlib.sha256(video).hexdigest())


@contextlib.contextmanager
def running(args):
    cmd=[sys.executable,__file__,str(args.data),"--worker","--port",str(args.port)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            ready=json.loads(child.stdout.readline())
            yield child,"http://127.0.0.1:"+str(ready["port"]),ready
        finally:
            if child.poll() is None:
                child.stdin.write("quit\n")
                child.stdin.flush()
                try: child.wait(timeout=7)
                except subprocess.TimeoutExpired:
                    child.kill()


def submit(child,seq):
    child.stdin.write(str(seq)+"\n")
    child.stdin.flush()
    return json.loads(child.stdout.readline())["event_id"]


def scenario(args):
    assert HERE.parent==Path("/tmp") and HERE.name.startswith("ea-storage-qa-")
    assert args.data.parent.parent==Path("/dev/shm") and args.data.parent.name.startswith("ea-storage-qa-")
    cmd=[sys.executable,__file__,str(args.data),"--worker","--legacy"]
    old=int(subprocess.check_output(cmd,text=True))
    changed=(HERE/"volume").resolve()
    badfile=HERE/"invalid-target-file"
    badfile.touch()
    out=dict(board="EA6530 .105",arch=platform.machine(),fixtures="bundled JPEG and H.264 MP4; controlled 512-dimensional vectors; isolated camera registry with zero sources",
             legacy_written_by_prior_store=True)
    with running(args) as (child, base, ready):
        out["first_server"]=ready
        out["web_via_http_sha256"]={}
        for asset in ("index.html", "app.js", "live-grid.js", "style.css"):
            route="/" if asset=="index.html" else "/"+asset
            status, body, _ = get(base,route)
            assert status==200 and body==(HERE/"app/web"/asset).read_bytes(), route
            out["web_via_http_sha256"]["web/"+asset]=hashlib.sha256(body).hexdigest()
        initial=Path(fetch(base,"/api/settings")["storage"]["media_path"])
        out["default_capacity"]=capacity(base,initial)
        assert volume(initial)["device"] != volume(changed)["device"]
        old_check=check_event(base,old,initial)
        new_default=submit(child,2)
        before_change=check_event(base,new_default,initial)
        out["setting_after_post"]=fetch(base,"/api/settings",{"media_path":str(changed)})
        out["selected_capacity"]=capacity(base,changed)
        new=submit(child,3)
        newer_check=check_event(base,new,changed)
        for other, folder in ((changed,Path(old_check["folder"]).name),(changed,Path(before_change["folder"]).name),(initial,Path(newer_check["folder"]).name)):
            assert not list(other.rglob(folder))
        out["before_restart"]=[check_event(base,old,initial),check_event(base,new_default,initial),newer_check]
        out["invalid_attempts"]=[]
        for value in [str(badfile),"relative/storage"]:
            error=fetch(base,"/api/settings",{"media_path":value},400)
            saved=fetch(base,"/api/settings")["storage"]["media_path"]
            assert Path(saved)==changed
            out["invalid_attempts"].append({"input":value,"http":400,"error":error,"unchanged":True})
        after_error=submit(child,4)
        out["write_after_error"]=check_event(base,after_error,changed)
        assert fetch(base,"/api/status")["cameras"]==[]
        # A missing switched volume must never write to the empty replacement directory.
        # Only rename our own isolated target. Nothing on the device is unmounted.
        parked=HERE/"isolated-volume-offline"
        changed.rename(parked)
        changed.mkdir(mode=0o700)
        try:
            stale=fetch(base,"/api/settings")["storage"]
            assert stale["available"] is False and Path(stale["media_path"])==changed, stale
            assert get(base,newer_check["public_video"])[0]==404
            assert get(base,old_check["public_image"])[0]==200
            child.stdin.write("6\n")
            child.stdin.flush()
            rejected=json.loads(child.stdout.readline())
            assert rejected.get("saved") is False and not list(changed.iterdir()), rejected
            out["simulated_offline"]={"method":"rename isolated target then present empty directory; mount table unchanged",
                "settings":stale,"selected_media_http":404,"original_media_http":200,"write":rejected,
                "wrong_volume_writes":0}
        finally:
            changed.rmdir()
            parked.rename(changed)
        assert check_event(base,new,changed)==newer_check
    with running(args) as (child, base, ready):
        out["restarted_server"]=ready
        assert out["first_server"]["pid"] != ready["pid"]
        out["restarted_capacity"]=capacity(base,changed)
        after=[check_event(base,eid,target) for eid,target in ((old,initial),(new_default,initial),(new,changed),(after_error,changed))]
        assert after[:3]==out["before_restart"] and after[3]==out["write_after_error"]
        out["after_restart"]=after
        fresh=submit(child,5)
        out["write_after_restart"]=check_event(base,fresh,changed)
    import sqlite3
    with sqlite3.connect('file:'+str(args.data/'event_library.sqlite3')+'?mode=ro',uri=True) as db:
        integrity=db.execute("PRAGMA integrity_check").fetchone()[0]
        count=db.execute("SELECT count(*) FROM events").fetchone()[0]
        assert integrity=="ok" and count==5, (integrity,count)
        out["sqlite_after_shutdown"]={"integrity_check":integrity,"event_rows":count}
    out["isolated_services_stopped"]=True
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--legacy",action="store_true")
    p.add_argument("--port",type=int,default=0)
    args=p.parse_args()
    if args.worker: worker(args)
    else: scenario(args)
