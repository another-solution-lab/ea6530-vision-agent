#!/usr/bin/env python3
"""Deploy a checked source-only overlay and automatically restore it on activation failure."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh-config", required=True)
    ap.add_argument("--host", default="ea-uu-target")
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in args.files:
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or p.parts[0] in ("data", "private", "models"):
            raise ValueError("Only relative application source paths may be deployed")
    old = json.loads(args.previous.read_text())["sha256"]
    expected = {name: old.get(name) for name in args.files}
    ssh = ["ssh", "-F", args.ssh_config, "-o", "ProxyJump=none", "-o", "ProxyCommand=none",
           "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "BatchMode=yes", args.host]
    remote = r'''import hashlib,json,pathlib,sys,tarfile,tempfile
r=pathlib.Path('/opt/ea6530-semantic-demo')
expected=json.loads(sys.argv[1])
for name,sha in expected.items():
 p=r/name;actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
 if actual!=sha:raise RuntimeError('Source changed since baseline: '+name)
stage=pathlib.Path(tempfile.mkdtemp(prefix='commercial-overlay-',dir='/var/tmp'))
with tarfile.open(stage/'rollback.tgz','w:gz')as t:
 for name in expected:
  if (r/name).is_file():t.add(r/name,arcname=name)
print(stage)
'''
    cmd = "python3 -c " + shlex.quote(remote) + " " + shlex.quote(json.dumps(expected))
    stage = subprocess.check_output(ssh + [cmd], text=True, timeout=15).strip()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name in args.files:
            archive.add(root / name, arcname=name)
    subprocess.run(ssh + ["mkdir -p " + shlex.quote(stage + "/new") + "\ntar -xzf - -C " + shlex.quote(stage + "/new")],
                   input=buf.getvalue(), check=True, timeout=20)
    activate = r'''import json,pathlib,shutil,subprocess,sys,tarfile
r=pathlib.Path('/opt/ea6530-semantic-demo');stage=pathlib.Path(sys.argv[1]);expected=json.loads(sys.argv[2])
unit='ea6530-semantic-demo'
static_only=all(name.startswith('web/') and pathlib.Path(name).suffix in ('.html','.js','.css') for name in expected)
try:
 if not static_only:subprocess.run(['systemctl','stop',unit],check=True,timeout=45)
 for name in expected:
  p=r/name;p.parent.mkdir(parents=True,exist_ok=True)
  incoming=p.with_name(p.name+'.incoming');shutil.copy2(stage/'new'/name,incoming);incoming.replace(p)
 py=[str(r/name) for name in expected if name.endswith('.py')]
 if py:subprocess.run(['python3','-m','py_compile',*py],check=True)
 if not static_only:subprocess.run(['systemctl','start',unit],check=True,timeout=45)
 subprocess.run(['systemctl','is-active',unit],check=True)
except BaseException:
 with tarfile.open(stage/'rollback.tgz') as t:
  for member in t:
   p=r/member.name;p.write_bytes(t.extractfile(member).read())
 for name,sha in expected.items():
  if sha is None:(r/name).unlink(missing_ok=True)
 subprocess.run(['systemctl','start',unit],timeout=45)
 raise
'''
    cmd = "python3 -c " + shlex.quote(activate) + " " + shlex.quote(stage) + " " + shlex.quote(json.dumps(expected))
    subprocess.run(ssh + [cmd], check=True, timeout=100)
    sha = dict(old)
    sha.update({name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in args.files})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"stage": stage, "sha256": sha, "rollback": stage+"/rollback.tgz"}, indent=2)+"\n")
    print("Source overlay activated, warmup and live validation remain required")


if __name__ == "__main__":
    main()
