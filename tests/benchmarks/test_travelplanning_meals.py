import pytest

from benchmark.deepplanning.travelplanning.evaluation.constraints_commonsense import check_meal_necessity


@pytest.mark.parametrize('arrival,expected', [('14:59', False), ('15:00', False), ('15:01', True)])
def test_no_meals_on_arrival(arrival, expected):
    day = {
        'current_city': 'from Shanghai to Beijing',
        'activities': [{
            'type': 'travel_intercity_public',
            'time_slot': f'12:00-{arrival}'
        }],
    }
    passed, message = check_meal_necessity([day], {'org': 'Shanghai'})
    assert passed is expected
    if not passed:
        assert 'Arrival 10:00-15:00' in message


@pytest.mark.parametrize('departure,expected', [('14:59', True), ('15:00', True), ('15:01', False)])
def test_no_meals_on_departure(departure, expected):
    days = [
        {
            'current_city': 'from Shanghai to Beijing',
            'activities': [{
                'type': 'travel_intercity_public',
                'time_slot': '17:00-19:00'
            }],
        },
        {
            'current_city': 'from Beijing to Shanghai',
            'activities': [{
                'type': 'travel_intercity_public',
                'time_slot': f'{departure}-18:00'
            }],
        },
    ]
    passed, message = check_meal_necessity(days, {'org': 'Shanghai'})
    assert passed is expected
    if not passed:
        assert 'Departure >15:00' in message
