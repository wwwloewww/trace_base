"""Generate schema artifacts from the validated record definitions."""
import json
from pathlib import Path
from trace_base.records import Capability, KnowledgePackage, Trajectory, SoftPromptModule

directory = Path(__file__).resolve().parents[1] / 'schemas'
directory.mkdir(exist_ok=True)
for model in (Capability, KnowledgePackage, Trajectory, SoftPromptModule):
    (directory / (model.__name__ + '.json')).write_text(json.dumps(model.model_json_schema(), indent=2) + '\n')
