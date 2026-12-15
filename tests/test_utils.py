# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from qwen_agent.utils.utils import extract_markdown_urls


def test_extract_markdown_urls_keeps_parentheses_in_destinations():
    markdown = '[docs](https://example.com/guide_(v2)/intro)'

    assert extract_markdown_urls(markdown) == ['https://example.com/guide_(v2)/intro']


def test_extract_markdown_urls_supports_images_and_escaped_parentheses():
    markdown = '![diagram](https://example.com/a\\(b\\).png) and [other](https://example.com/other)'

    assert extract_markdown_urls(markdown) == [
        r'https://example.com/a\(b\).png',
        'https://example.com/other',
    ]


def test_extract_markdown_urls_handles_many_unclosed_links():
    markdown = '[unfinished](' * 5000 + '[valid](https://example.com/a_(b))'
    assert extract_markdown_urls(markdown) == ['https://example.com/a_(b)']


def test_extract_markdown_urls_handles_nested_and_surrounding_parentheses():
    markdown = '(See [nested](https://example.com/a_(b_(c))) and [next](next).)'
    assert extract_markdown_urls(markdown) == ['https://example.com/a_(b_(c))', 'next']
