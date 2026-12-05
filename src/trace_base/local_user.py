"""Native user transport using a frozen, stateless-per-request GPU actor."""


class RoleSeparatedActor:
    """Route private simulator requests to a separate decoding configuration."""
    def __init__(self, student, user):
        self.student, self.user, self.model = student, user, student.model

    @property
    def identity(self):
        return {**self.student.identity, 'local_user_decoding': {
            'enable_thinking': self.user.enable_thinking,
            'max_new_tokens': self.user.max_new_tokens}}

    def complete(self, request_id, messages, tools=None, **settings):
        if ':user:' in request_id:
            if tools:
                raise ValueError('local simulator cannot receive tools')
            return self.user.complete(request_id, messages, [], **settings)
        return self.student.complete(request_id, messages, tools, **settings)


class LocalUser:
    supports_attempt_limits = True
    mock = False

    def __init__(self, actor):
        identity = actor.identity
        if (identity.get('use_prompt') or identity.get('module_ids')
                or identity.get('enable_thinking', False)
                or identity.get('text_package_sha256') is not None):
            raise ValueError('local user requires a bare non-thinking actor')
        self.actor, self.model = actor, actor.model
        self.identity = {'role': 'native_user_simulator', 'transport': 'resident_fresh_kv',
                         'student_identity': identity}

    def complete(self, request_id, messages, tools=None, **settings):
        if ':user:' not in request_id or tools:
            raise ValueError('local user accepts only native simulator requests without tools')
        # No history is retained here. The native simulator owns its private
        # role-flipped history; the student gets only the outward user response.
        return self.actor.complete(request_id, messages, [], **settings)
