import pytest

from qwen_agent.tools.storage import Storage


def test_unknown_operate_raises(tmp_path):
    storage = Storage({"storage_root_path": str(tmp_path)})
    with pytest.raises(ValueError, match="Unknown operate"):
        storage.call({"operate": "read", "key": "/"})


def test_scan_still_works(tmp_path):
    storage = Storage({"storage_root_path": str(tmp_path)})
    storage.call({"operate": "put", "key": "/a.txt", "value": "hello"})
    assert storage.call({"operate": "scan", "key": "/"}) == "/a.txt: hello"
