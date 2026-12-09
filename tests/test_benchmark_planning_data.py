"""Synthetic role/archive fixtures; no real DeepPlanning query or database."""
import contextlib
import hashlib
import io
import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from dormant_kv.benchmark_data import SealedTaskStore,freeze_manifest
from dormant_kv.benchmark_planning_data import PlanningScenarioStore,step0_rows


class PlanningDataTests(unittest.TestCase):
    def fixture(self,root):
        row={'id':'Travel-EN:1','category':'Travel-EN','level':None,'task':{'id':1,'query':'synthetic request','meta_info':{'secret':'not an agent input'}}}
        manifest=root/'deepplanning_split.json'
        fingerprint=freeze_manifest(manifest,{'benchmark':'DeepPlanning','roles':{'train_r1':[{'id':row['id'],'category':row['category']}],'test':[{'id':'Travel-EN:2','category':'Travel-EN'}]}})
        (root/'train_r1.jsonl').write_text(json.dumps(row)+'\n')
        decision=root/'decision.json';decision.write_text(json.dumps({'approved_for_research':True,'source':'explicit user split decision','split_sha256':fingerprint}))
        sources=root/'sources';sources.mkdir();archive=sources/'database_en.zip'
        with zipfile.ZipFile(archive,'w') as bundle:
            bundle.writestr('database_en/id_1/trains/trains.csv','train_id\ntrain_1\n')
            bundle.writestr('database_en/id_2/trains/trains.csv','SYNTHETIC_SEALED_CONTENT_MUST_NOT_READ')
        digest=hashlib.sha256(archive.read_bytes()).hexdigest()
        return row,manifest,decision,sources,digest

    def test_scene_decision_must_precede_any_task_file_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row,manifest,decision,sources,digest=self.fixture(root)
            decision.write_text('{}')
            with patch.object(SealedTaskStore,'load') as load:
                with self.assertRaises(PermissionError):PlanningScenarioStore(root,manifest,decision,sources,root/'cache',role='train_r1')
                load.assert_not_called()

    def test_only_authorized_scene_payload_is_read_and_missing_optional_files_stay_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row,manifest,decision,sources,digest=self.fixture(root)
            original=zipfile.ZipFile.read;reads=[]
            def guarded(archive,member,*args,**kwargs):
                name=member.filename if isinstance(member,zipfile.ZipInfo) else member
                if not name.startswith('database_en/id_1/'):raise AssertionError('Unauthorized scene payload access')
                reads.append(name);return original(archive,member,*args,**kwargs)
            with patch('dormant_kv.benchmark_planning_data.ARCHIVES',{'database_en.zip':digest}),patch.object(zipfile.ZipFile,'read',guarded):
                store=PlanningScenarioStore(root,manifest,decision,sources,root/'cache',role='train_r1')
                scenario=store.materialize(row)
                with self.assertRaises(PermissionError):store.materialize({**row,'id':'Travel-EN:2'})
            self.assertEqual(reads,['database_en/id_1/trains/trains.csv'])
            inventory=json.loads((scenario/'scenario-inventory.json').read_text())
            self.assertIn('flights/flights.csv',inventory['official_absent_files'])
            self.assertFalse((scenario/'flights/flights.csv').exists())
            self.assertEqual(inventory['role'],'train_r1')

    def test_changed_source_archive_rejected_before_case_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row,manifest,decision,sources,digest=self.fixture(root)
            store=PlanningScenarioStore(root,manifest,decision,sources,root/'cache',role='train_r1')
            with patch.object(zipfile,'ZipFile') as archive:
                with self.assertRaisesRegex(ValueError,'archive changed'):store.materialize(row)
                archive.assert_not_called()

    def test_partition_must_match_ordered_frozen_role_before_model_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row,manifest,decision,sources,digest=self.fixture(root)
            (root/'train_r1.jsonl').write_text(json.dumps({**row,'id':'Travel-EN:2'})+'\n')
            with self.assertRaisesRegex(ValueError,'identities/order'):SealedTaskStore(root,manifest).load('train_r1')

    def test_step0_keeps_prescribed_train_identity_cohorts(self):
        rows=[{'id':f'{category}:{i}','category':category} for category in ('Shopping-EN','Travel-EN','Travel-ZH') for i in range(50)]
        self.assertEqual(step0_rows(rows,'determinism'),rows[:15])
        sweet=step0_rows(rows,'sweetspot');self.assertEqual(len(sweet),24)
        for category in ('Travel-EN','Travel-ZH','Shopping-EN'):
            self.assertEqual([r['id'] for r in sweet if r['category']==category],[r['id'] for r in rows if r['category']==category][:8])

    def test_session_uses_official_absent_database_behavior_and_keeps_hidden_metadata_private(self):
        from dormant_kv.deepplanning_env import PlanningSession
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row,manifest,decision,sources,digest=self.fixture(root)
            with patch('dormant_kv.benchmark_planning_data.ARCHIVES',{'database_en.zip':digest}):
                scenario=PlanningScenarioStore(root,manifest,decision,sources,root/'cache',role='train_r1').materialize(row)
            vendor=root/'vendor';tools=vendor/'travelplanning/tools';tools.mkdir(parents=True)
            (tools/'tool_schema_en.json').write_text(json.dumps([{'name':'query_flight_info','parameters':{'type':'object'}}]))
            class Tool:
                def __init__(self,cfg):self.cfg=cfg;print('official tool data stays in the remote log')
            prompts=types.SimpleNamespace(get_system_prompt=lambda language:'system rules',
                get_format_convert_prompt=lambda language:'JSON Output Schema Definition\n{}\nComplete Example')
            capture=io.StringIO()
            with patch('dormant_kv.deepplanning_env.load_tools',return_value={'query_flight_info':Tool}), \
                 patch('dormant_kv.deepplanning_env.load_file_module',return_value=prompts),contextlib.redirect_stdout(capture):
                session=PlanningSession(row,vendor,scenario,root/'work')
            self.assertEqual(session.instances['query_flight_info'].cfg,{'language':'en'})
            self.assertEqual(session.tools[0]['type'],'function')
            self.assertNotIn('not an agent input',str(session.initial_messages))
            self.assertEqual(capture.getvalue(),'')
            self.assertIn('official tool data',(root/'work/official-tools.log').read_text())
