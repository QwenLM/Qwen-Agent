import os

import pytest

from qwen_agent.tools.storage import KeyNotExistsError, Storage


@pytest.fixture
def storage(tmp_path):
    root = tmp_path / 'root'
    return Storage({'storage_root_path': str(root)}), tmp_path


def test_put_get_scan_delete_roundtrip(storage):
    tool, _ = storage
    assert 'Successfully saved' in tool.call({'operate': 'put', 'key': '/notes/a.txt', 'value': 'hello'})
    assert tool.call({'operate': 'get', 'key': '/notes/a.txt'}) == 'hello'
    # scan reports keys with the platform separator, so only check the file name and value
    assert 'a.txt: hello' in tool.call({'operate': 'scan', 'key': '/notes'})
    assert 'Successfully deleted' in tool.call({'operate': 'delete', 'key': '/notes/a.txt'})
    with pytest.raises(KeyNotExistsError):
        tool.call({'operate': 'get', 'key': '/notes/a.txt'})


@pytest.mark.parametrize('key', ['../escape.txt', '/../escape.txt', 'a/../../escape.txt', '//escape.txt'])
def test_put_cannot_escape_root(storage, key):
    tool, tmp_path = storage
    outside_before = set(os.listdir(tmp_path))
    if key == '//escape.txt':
        # A doubled leading slash used to make os.path.join discard the root; it must now stay inside the root.
        tool.call({'operate': 'put', 'key': key, 'value': 'x'})
        assert os.path.isfile(os.path.join(tool.root, 'escape.txt'))
        assert not os.path.exists('/escape.txt')
        return
    with pytest.raises(ValueError, match='escapes storage_root_path'):
        tool.call({'operate': 'put', 'key': key, 'value': 'x'})
    assert set(os.listdir(tmp_path)) == outside_before
    assert not (tmp_path / 'escape.txt').exists()


def test_get_delete_scan_cannot_touch_files_outside_root(storage):
    tool, tmp_path = storage
    secret = tmp_path / 'secret.txt'
    secret.write_text('top secret')

    with pytest.raises(ValueError, match='escapes storage_root_path'):
        tool.call({'operate': 'get', 'key': '../secret.txt'})
    with pytest.raises(ValueError, match='escapes storage_root_path'):
        tool.call({'operate': 'delete', 'key': '../secret.txt'})
    with pytest.raises(ValueError, match='escapes storage_root_path'):
        tool.call({'operate': 'scan', 'key': '..'})
    assert secret.read_text() == 'top secret'


def test_absolute_looking_key_is_confined_to_root(storage):
    tool, tmp_path = storage
    target = tmp_path / 'outside.txt'
    target.write_text('keep')
    # `//<abs path>` previously dropped the root and deleted the file outside of it. It must either stay confined
    # to the root (POSIX) or be rejected (Windows drive paths); the outside file must survive in both cases.
    try:
        tool.call({'operate': 'delete', 'key': '/' + str(target)})
    except ValueError as e:
        assert 'escapes storage_root_path' in str(e)
    assert target.read_text() == 'keep'


@pytest.mark.skipif(not hasattr(os, 'symlink'), reason='symlinks unavailable')
def test_symlink_pointing_outside_root_is_rejected(storage):
    tool, tmp_path = storage
    outside = tmp_path / 'outside_dir'
    outside.mkdir()
    link = os.path.join(tool.root, 'link')
    try:
        os.symlink(str(outside), link)
    except OSError:
        pytest.skip('symlink creation not permitted')
    with pytest.raises(ValueError, match='escapes storage_root_path'):
        tool.call({'operate': 'put', 'key': 'link/x.txt', 'value': 'x'})
    assert not (outside / 'x.txt').exists()
