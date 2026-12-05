"""One student system context for native execution and demonstration training."""


def student_system_prompt(domain_policy):
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    return SYSTEM_PROMPT.format(agent_instruction=AGENT_INSTRUCTION, domain_policy=domain_policy) + (
        '\nTransport format: choose exactly one action per assistant turn. '
        'When calling one or more tools, leave the assistant content empty; '
        'do not include a preamble, progress update, explanation or confirmation. '
        'When speaking to the user, emit text with no tool calls. '
        'After receiving tool results, you may speak in a separate turn.\n')
