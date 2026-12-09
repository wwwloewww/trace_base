"""Role-scoped DeepPlanning scenario extraction from existing pinned archives."""
import hashlib
import json
import os
import re
import tarfile
import zipfile
from pathlib import Path

from .benchmark_data import SealedTaskStore,freeze_manifest

ARCHIVES={
    'database_en.zip':'030c4914166d067632d92b2bba7b4dc6b065c33e3c98dbd33cd0c617f12a141d',
    'database_zh.zip':'31ceecd0ae14a55ba2a4369d827a0e121e579382ae9928b2c4ee5e4b05b9e29b',
    'database_level1.tar.gz':'632a3b5d0db1fa0717474b9361b2d7102aeb7e1f00c32cb842f012ff7adf8000',
    'database_level2.tar.gz':'58b65bff1f5e9eefb580b02202ef1394a87f8d82466a7aff5e1329a812e16d55',
    'database_level3.tar.gz':'eff61a838f55fad677499adc77405b480d08de87b97b409737b67e0abce610e7'}
TRAVEL_FILES={'trains/trains.csv','hotels/hotels.csv','flights/flights.csv',
    'locations/locations_coords.csv','restaurants/restaurants.csv',
    'transportation/distance_matrix.csv','attractions/attractions.csv'}
SHOPPING_FILES={'products.jsonl','user_info.json','cart.json','validation_cases.json'}


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(8*1024*1024):value.update(block)
    return value.hexdigest()


def require_split_decision(manifest,decision):
    """A receipt is written only after the pending explicit split decision."""
    fingerprint=digest(manifest);value=json.loads(Path(decision).read_text())
    if (value.get('approved_for_research') is not True or value.get('split_sha256')!=fingerprint
            or value.get('source')!='explicit user split decision'):
        raise PermissionError('The approved frozen scene split must be bound before task access')
    return fingerprint


def scenario_identity(row):
    category=row['category'];raw=str(row['task']['id'])
    if not re.fullmatch(r'[0-9]+',raw):raise ValueError('Unexpected official numeric scenario identity')
    if category in {'Travel-EN','Travel-ZH'}:
        language='en' if category=='Travel-EN' else 'zh'
        identity=category+':'+raw;archive=f'database_{language}.zip';prefix=f'database_{language}/id_{raw}/'
        allowed=TRAVEL_FILES
    elif category=='Shopping-EN' and row.get('level') in (1,2,3):
        level=row['level'];identity=f'Shopping-EN:level{level}:'+raw
        archive=f'database_level{level}.tar.gz';prefix=f'database_level{level}/case_{raw}/';allowed=SHOPPING_FILES
    else:raise ValueError('Unknown official planning category/level')
    if row['id']!=identity:raise ValueError('Query identity does not match the authorized scenario')
    return archive,prefix,allowed


class PlanningScenarioStore:
    def __init__(self,data_root,manifest,decision,sources,cache,*,role,release=None):
        self.fingerprint=require_split_decision(manifest,decision)
        self.store=SealedTaskStore(data_root,manifest)
        self.rows=self.store.load(role,release=release)
        self.by_id={r['id']:r for r in self.rows};self.role=role
        self.sources=Path(sources);self.cache=Path(cache)/self.fingerprint/role;self.verified=set()

    def materialize(self,row):
        if row.get('id') not in self.by_id or row!=self.by_id[row['id']]:
            raise PermissionError('Scenario is outside the explicitly authorized task role')
        name,prefix,allowed=scenario_identity(row);source=self.sources/name
        if name not in self.verified:
            if digest(source)!=ARCHIVES[name]:raise ValueError('Pinned planning database archive changed')
            self.verified.add(name)
        directory=self.cache/row['id'];directory.mkdir(parents=True,exist_ok=True);files={}
        def save(relative,data):
            if relative in files:raise ValueError('Duplicate official scenario member')
            target=directory/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=data:raise ValueError('Existing official scenario bytes changed')
            else:
                pending=target.with_name(target.name+f'.{os.getpid()}.writing');pending.write_bytes(data);pending.replace(target)
            target.chmod(0o444);files[relative]=hashlib.sha256(data).hexdigest()
        if name.endswith('.zip'):
            with zipfile.ZipFile(source) as archive:
                for member in archive.infolist():
                    if not member.filename.startswith(prefix):continue
                    relative=member.filename[len(prefix):]
                    if relative not in allowed:continue
                    if member.is_dir() or (member.external_attr>>16)&0o170000==0o120000:
                        raise ValueError('Unsupported scenario archive member')
                    # No payload reader is invoked for any other scene.
                    save(relative,archive.read(member))
        else:
            with tarfile.open(source) as archive:
                for member in archive:
                    if not member.name.startswith(prefix):continue
                    relative=member.name[len(prefix):]
                    if relative not in allowed:continue
                    if not member.isfile():raise ValueError('Unsupported scenario archive member')
                    save(relative,archive.extractfile(member).read())
        if not files or (row['category']=='Shopping-EN' and set(files)!=SHOPPING_FILES):
            raise FileNotFoundError('Official authorized scenario is missing required database assets')
        inventory={'task_id':row['id'],'role':self.role,'split_sha256':self.fingerprint,
            'archive_name':name,'archive_sha256':ARCHIVES[name],'files_sha256':files,
            'official_absent_files':sorted(allowed-set(files)),'paid_API_requests':0}
        freeze_manifest(directory/'scenario-inventory.json',inventory)
        return directory


def step0_rows(rows,phase):
    if phase=='determinism':
        if len(rows)<15:raise ValueError('Frozen train cohort is too small')
        return rows[:15]
    if phase!='sweetspot':raise ValueError('Unknown fixed Step 0 phase')
    chosen=[]
    for category in ('Travel-EN','Travel-ZH','Shopping-EN'):
        subset=[r for r in rows if r['category']==category][:8]
        if len(subset)!=8:raise ValueError('Expected eight frozen train tasks per category')
        chosen.extend(subset)
    return chosen
