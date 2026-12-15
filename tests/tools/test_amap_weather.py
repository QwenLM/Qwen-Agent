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

from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

from qwen_agent.tools.amap_weather import AmapWeather


@pytest.fixture
def city_archive():
    workbook = BytesIO()
    pd.DataFrame({'中文名': ['海淀区'], 'adcode': [110108], 'citycode': ['010']}).to_excel(workbook, index=False)
    archive = BytesIO()
    with ZipFile(archive, 'w') as zipped:
        zipped.writestr('AMap_adcode_citycode.xlsx', workbook.getvalue())
    return archive.getvalue()


def test_weather_loads_official_city_archive_and_queries_adcode(monkeypatch, city_archive):
    download = Mock(content=city_archive)
    weather_response = Mock()
    weather_response.json.return_value = {'status': '1', 'lives': [{'weather': '晴', 'temperature': '20'}]}
    get = Mock(side_effect=[download, weather_response])
    monkeypatch.setattr('qwen_agent.tools.amap_weather.requests.get', get)

    tool = AmapWeather({'token': 'test-token'})

    download.raise_for_status.assert_called_once_with()
    get.assert_called_once_with('https://a.amap.com/lbs/static/code_resource/AMap_adcode_citycode.zip', timeout=30)
    assert tool.get_city_adcode('海淀区') == 110108
    assert tool.call({'location': '海淀区'}) == '海淀区的天气是晴温度是20度。'
    assert 'city=110108' in get.call_args.args[0]
    with pytest.raises(ValueError, match='not found'):
        tool.get_city_adcode('unknown-city')


def test_weather_rejects_failed_city_archive_download(monkeypatch):
    download = Mock()
    download.raise_for_status.side_effect = requests.HTTPError('city-code download failed')
    monkeypatch.setattr('qwen_agent.tools.amap_weather.requests.get', Mock(return_value=download))

    with pytest.raises(requests.HTTPError, match='city-code download failed'):
        AmapWeather({'token': 'test-token'})
