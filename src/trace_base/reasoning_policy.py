"""Explicit versioned maximum reasoning policy for API roles."""
EFFORT = {'kimi-k3.1-pro': None, 'qwen4-max': 'xhigh',
          'qwen3.8-max-0902': 'max', 'qwen3.8-flash': 'max',
          'deepseek-v4.1-flash-1017': 'max'}

def role_options(config, role):
    api = config['api']
    diagnostic = config.get('diagnostic', {})
    mode = diagnostic.get('simulator_mode')
    if mode is not None:
        if diagnostic.get('stage') not in {'D1', 'D2', 'D5'} or mode not in {'S0', 'S1', 'S2', 'S3', 'S4'}:
            raise ValueError('simulator override requires explicit D1 S0/S1/S2 configuration')
        if api.get('reasoning_policy') != 'highest_v1':
            raise ValueError('D1 must preserve highest reasoning for other roles')
        simulator = 'Qwen/Qwen3-8B' if mode in {'S3', 'S4'} else 'qwen4-max' if mode == 'S2' else 'qwen3.8-flash'
        if api['user_simulator'] != simulator or api['judge'] != 'qwen4-max':
            raise ValueError('D1 requires frozen simulator and judge identities')
        if role == 'user_simulator' and mode in {'S1', 'S2', 'S3', 'S4'}:
            return {'enable_thinking': False, 'reasoning_effort': None}
    if api.get('reasoning_policy') == 'highest_v1':
        model = api[role]
        if model not in EFFORT:
            raise ValueError('highest reasoning policy needs a verified model mapping')
        return {'enable_thinking': True, 'reasoning_effort': EFFORT[model]}
    prefix = 'executor' if role == 'executor_b' else role
    return {'enable_thinking': api.get(prefix + '_enable_thinking', False),
            'reasoning_effort': api.get(prefix + '_reasoning_effort')}
