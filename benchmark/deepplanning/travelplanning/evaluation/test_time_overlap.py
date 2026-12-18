from .constraints_commonsense import check_time_no_overlap


def day(slot):
    return {'activities': [{'type': 'transportation', 'time_slot': slot}]}


def test_overnight_activity_conflicts_with_next_morning():
    valid, reason = check_time_no_overlap([day('23:30-01:00'), day('00:30-02:00')])
    assert not valid
    assert 'D2' in reason


def test_separate_days_and_touching_endpoints_are_valid():
    plans = [day('23:30-01:00'), day('01:00-02:00'), day('01:00-02:00')]
    assert check_time_no_overlap(plans) == (True, None)
