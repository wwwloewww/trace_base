"""Keep mapped library copies intact for their actor's entire lifetime."""
import importlib,os,socket,tempfile
from pathlib import Path
from types import SimpleNamespace

class LoadedLibraryTemporaryDirectory:
    def __init__(self,suffix=None,prefix=None,dir=None,**unused):
        self.name=tempfile.mkdtemp(suffix=suffix or '',prefix=prefix or 'mapped-lib-',dir=dir)
    def __enter__(self):return self.name
    def __exit__(self,*unused):return False
    # ctypes retains each distinct library mapping. Unlinking mapped libraries
    # pins POSIX disk blocks and is unsafe on FUSE (SIGBUS). Reclaim this exact
    # actor's private scratch only after its process has exited, never here.
    def cleanup(self):pass

def prepare_temporary_storage(model):
    root=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/temp')/socket.gethostname()/('actor-'+model)/('pid-'+str(os.getpid()))
    root.mkdir(parents=True,exist_ok=True);os.environ.update(TMPDIR=str(root),TMP=str(root),TEMP=str(root));tempfile.tempdir=str(root)
    module=importlib.import_module('fast_downward.interface')
    module.tempfile=SimpleNamespace(TemporaryDirectory=LoadedLibraryTemporaryDirectory)
    return root
