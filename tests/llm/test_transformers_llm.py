from types import SimpleNamespace

import pytest

from qwen_agent.llm.schema import Message
from qwen_agent.llm.transformers_llm import Transformers


def test_text_chat_template_returns_tensor_inputs():
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({'hello': 0, 'assistant': 1}))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend = Transformers.__new__(Transformers)
    backend._support_multimodal_input = False
    backend.hf_model = SimpleNamespace(device='cpu')
    backend.tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        chat_template="{{ messages[0]['content'] }}{% if add_generation_prompt %} assistant{% endif %}",
    )

    inputs = backend._get_inputs([Message('user', 'hello')])

    assert torch.equal(inputs['input_ids'], torch.tensor([[0, 1]]))
    assert torch.equal(inputs['attention_mask'], torch.tensor([[1, 1]]))
