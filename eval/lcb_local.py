"""Local public + private LiveCodeBench judge; never run a submission in the parent."""
import base64, json, pickletools, subprocess, tempfile, zlib
from pathlib import Path


def cases(row):
    public=json.loads(row['public_test_cases'])
    raw=zlib.decompress(base64.b64decode(row['private_test_cases']))
    # Only accept a string literal. Do not deserialize executable pickle data.
    strings=[arg for op,arg,_ in pickletools.genops(raw) if op.name in ('BINUNICODE','BINUNICODE8','SHORT_BINUNICODE')]
    assert len(strings)==1
    private=json.loads(strings[0])
    assert private
    return public+private


def one(code,fn,inp):
    args=[json.loads(line) for line in inp.splitlines() if line.strip()] if fn else None
    payload=(json.dumps([code,fn,args])+'\n'+('' if fn else inp+'\n')).encode()
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            p=subprocess.run(['/usr/bin/python3','-I','-S','-B',str(Path(__file__).with_name('lcb_child.py').resolve()),root],
                             cwd=root,env={'LC_ALL':'C.UTF-8'},input=payload,stdout=out,stderr=err,timeout=8,close_fds=True)
        except subprocess.TimeoutExpired:
            return None
        err.seek(0)
        if err.readline()!=b'isolated\n':
            raise RuntimeError('LCB isolation unavailable')
        if p.returncode: return None
        out.seek(0)
        return out.read().decode(errors='replace').strip()


def judge(code,row):
    if not code.strip():return False,0
    fn=json.loads(row['metadata']).get('func_name')
    for i,t in enumerate(cases(row),1):
        got=one(code,fn,t['input'])
        if got is None:return False,i
        if fn:
            try:
                if json.loads(got)!=json.loads(t['output']):return False,i
            except (ValueError,TypeError):return False,i
        elif got.split()!=t['output'].split():return False,i
    return True,i
