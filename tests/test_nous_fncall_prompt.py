from qwen_agent.llm.fncall_prompts.nous_fncall_prompt import NousFnCallPrompt
from qwen_agent.llm.schema import ASSISTANT, USER, ContentItem, Message


def test_zero_argument_tool_call_is_kept():
    prompt = NousFnCallPrompt()
    messages = [
        Message(role=USER, content=[ContentItem(text="list the files please")]),
        Message(
            role=ASSISTANT,
            content=[ContentItem(text='Sure.\n<tool_call>\n{"name": "list_files"}\n</tool_call>')],
        ),
    ]
    result = prompt.postprocess_fncall_messages(messages)
    calls = [m.function_call for m in result if m.function_call]
    assert len(calls) == 1
    assert calls[0].name == "list_files"
    assert calls[0].arguments == "{}"
