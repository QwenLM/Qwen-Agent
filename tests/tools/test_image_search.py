# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import threading

from qwen_agent.tools import image_search


class _FakeResponse:

    def __init__(self, payload=None, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = ''

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _serp_item(position, url, title='t'):
    return {'position': position, 'original': url, 'title': title, 'link': 'https://example.com'}


def test_serper_search_checks_urls_concurrently(monkeypatch):
    items = [_serp_item(i, f'https://img.example/{i}.jpg') for i in range(4)]
    items.append(_serp_item(4, 'https://img.example/dead.jpg'))
    # Every HEAD request waits for the other three, which only works if they are in flight at the same time.
    barrier = threading.Barrier(4, timeout=2)

    def fake_head(url, timeout, allow_redirects):
        if 'dead' in url:
            return _FakeResponse(status_code=404)
        barrier.wait()
        return _FakeResponse()

    monkeypatch.setattr(image_search, 'SERPAPI_IMAGE_SEARCH_KEY', 'key')
    monkeypatch.setattr(image_search.requests, 'get', lambda *a, **k: _FakeResponse({'image_results': items}))
    monkeypatch.setattr(image_search.requests, 'head', fake_head)

    results = image_search.serper_search('https://example.com/query.jpg')

    # Order of the search results is kept and the inaccessible image is dropped.
    assert [r.id for r in results] == ['0', '1', '2', '3']


def test_serper_search_checks_duplicate_urls_once_and_keeps_longer_title(monkeypatch):
    items = [
        _serp_item(0, 'https://img.example/a.jpg', title='long title'),
        _serp_item(1, 'https://img.example/a.jpg', title='short'),
        _serp_item(2, 'https://img.example/b.jpg'),
        {
            'position': 3,
            'thumbnail': 'https://img.example/c.jpg',
            'title': 'thumb',
            'link': 'x'
        },
    ]
    head_calls = []

    def fake_head(url, timeout, allow_redirects):
        head_calls.append(url)
        return _FakeResponse()

    monkeypatch.setattr(image_search, 'SERPAPI_IMAGE_SEARCH_KEY', 'key')
    monkeypatch.setattr(image_search.requests, 'get', lambda *a, **k: _FakeResponse({'inline_images': items}))
    monkeypatch.setattr(image_search.requests, 'head', fake_head)

    results = image_search.serper_search('https://example.com/query.jpg')

    assert sorted(head_calls) == ['https://img.example/a.jpg', 'https://img.example/b.jpg', 'https://img.example/c.jpg']
    assert [(r.imgurl, r.title) for r in results] == [('https://img.example/a.jpg', 'long title'),
                                                      ('https://img.example/b.jpg', 't'),
                                                      ('https://img.example/c.jpg', 'thumb')]


def test_serper_search_passes_a_timeout(monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen['timeout'] = timeout
        return _FakeResponse({'image_results': []})

    monkeypatch.setattr(image_search, 'SERPAPI_IMAGE_SEARCH_KEY', 'key')
    monkeypatch.setattr(image_search.requests, 'get', fake_get)

    assert image_search.serper_search('https://example.com/query.jpg') == []
    assert seen['timeout']
