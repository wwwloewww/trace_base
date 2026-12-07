"""Install only the authorized additional train games into an idle actor root."""
import argparse,hashlib,json,os
from pathlib import Path
from zipfile import ZipFile

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.spec.read_text());archive=a.root/spec['archive_path']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==spec['archive_sha256']
    allowed=set(spec['task_ids']);assert len(allowed)==len(spec['task_ids'])
    with ZipFile(archive) as z:
        for name in z.namelist():
            path=Path(name);assert not path.is_absolute() and '..' not in path.parts
            assert path.parts[0]=='train' and str(path.parent.relative_to('train')) in allowed
        z.extractall(a.root/'games')
    out=Path(os.environ['TRACE_JOB_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    (out/'installed.json').write_text(json.dumps({'passed':True,'split':'train','games':len(allowed),'archive_sha256':spec['archive_sha256'],'model_reload':False})+'\n')

if __name__=='__main__':main()
