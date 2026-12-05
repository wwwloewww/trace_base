"""Versioned strict contracts for stored research records (not fixture records)."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal[1] = 1
    mock: bool


class Capability(Record):
    capability_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    definition: str = Field(min_length=1)
    discovery_version: str
    diagnostic_student_id: str
    diagnostic_module_ids: list[str]
    evidence_task_ids: list[str]
    evidence_trajectory_ids: list[str]
    label_run_ids: list[str]
    coverage: float | None
    contrastive_gap: float | None
    consistency_count: int = Field(ge=0)
    selection_status: Literal['candidate', 'selected', 'rejected', 'insufficient_evidence']
    selection_reason: str


class KnowledgePackage(Record):
    package_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    parent_version: int | None
    capability_id: str = Field(min_length=1)
    capability_definition: str = Field(min_length=1)
    applicability: list[str] = Field(min_length=1)
    non_applicability: list[str]
    expert_principles: list[str] = Field(min_length=1)
    decision_rules: list[str] = Field(min_length=1)
    execution_procedure: list[str] = Field(min_length=1)
    pitfalls_and_recovery: list[str] = Field(min_length=1)
    observable_behavior_checks: list[str] = Field(min_length=1)
    matched_task_ids: list[str] = Field(min_length=1)
    task_match_rationales: dict[str, str]
    revision_hypothesis: str
    change_summary: str

    @model_validator(mode='after')
    def matching(self):
        if len(self.matched_task_ids) != len(set(self.matched_task_ids)):
            raise ValueError('duplicate matched task IDs')
        if set(self.matched_task_ids) != set(self.task_match_rationales):
            raise ValueError('every matched task requires exactly one rationale')
        if self.version == 1 and self.parent_version is not None:
            raise ValueError('initial package must not have a parent')
        if self.version > 1 and (self.parent_version is None or self.parent_version >= self.version):
            raise ValueError('revision requires an earlier parent')
        return self


class Trajectory(Record):
    trajectory_id: str
    task_id: str
    split: Literal['train_diagnose', 'train_demo', 'validation', 'test']
    environment_version: str
    seed: int
    producer_role: Literal['student', 'executor_b']
    producer_model: str
    producer_identity: dict = Field(default_factory=dict)
    package_id: str | None
    package_version: int | None
    messages: list[dict]
    tool_calls: list[dict]
    tool_results: list[dict]
    terminal_status: Literal['completed', 'truncated', 'model_error', 'environment_error']
    benchmark_score: float | None
    success: bool | None
    behavior_check_results: dict
    validation_errors: list[str]
    api_usage: dict
    estimated_cost: float | None = Field(ge=0)
    latency: float = Field(ge=0)

    @model_validator(mode='after')
    def validity(self):
        from .contracts import validate_messages
        if self.terminal_status == 'completed':
            validate_messages(self.messages)
            if self.success is None or self.benchmark_score is None:
                raise ValueError('completed trajectory requires evaluation')
            flattened = [call for message in self.messages for call in message.get('tool_calls', [])]
            results = [message for message in self.messages if message.get('role') == 'tool']
            if self.tool_calls != flattened or self.tool_results != results:
                raise ValueError('tool record summaries must match the raw trajectory')
        elif self.terminal_status == 'environment_error' and (self.success is not None or self.benchmark_score is not None):
            raise ValueError('infrastructure failure is not a benchmark zero')
        if self.success is not None and (self.benchmark_score is None or not 0 <= self.benchmark_score <= 1):
            raise ValueError('invalid evaluated score')
        return self


class SoftPromptModule(Record):
    module_id: str
    capability_id: str
    package_id: str
    package_version: int
    student_model_revision: str
    tokenizer_revision: str
    chat_template_hash: str
    prompt_method: Literal['input_embedding_prompt_tuning']
    prompt_length: int = Field(gt=0)
    embedding_dimension: int = Field(gt=0)
    initialization: str
    training_config: dict
    training_seed: int
    demo_dataset_hash: str
    checkpoint_path: str
    checkpoint_hash: str
    validation_results: dict
    enabled_module_context: list[str]
    status: Literal['candidate', 'accepted', 'rejected', 'archived']
    parent_module_id: str | None
