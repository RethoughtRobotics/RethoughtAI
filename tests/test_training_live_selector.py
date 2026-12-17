"""The left navigator's model selector (training/live.py Selector)."""

from training.live import Selector


def test_follows_the_newest_until_turned():
    s = Selector()
    s.turn(10, 3)
    assert s.picked(3) == 3 and s.picked(5) == 5


def test_wheel_scrolls_and_wraps_at_256():
    s = Selector()
    s.turn(1, 5)
    s.turn(255, 5)  # two clicks back across the wrap
    assert s.picked(5) == 3
    s.turn(0, 5)  # one forward
    assert s.picked(5) == 4


def test_scrolling_stops_at_the_ends_and_rejoins_the_newest():
    s = Selector()
    s.turn(100, 4)
    s.turn(90, 4)
    assert s.picked(4) == 1
    s.turn(120, 4)
    assert s.picked(4) == 4 and s.choice is None
    assert s.picked(6) == 6  # back on the newest, it follows new models again


def test_ok_serves_the_pick_once_and_back_returns_to_the_one_before():
    s = Selector()
    assert s.ok(0) is None  # no model yet
    assert s.ok(2) == 2 and s.ok(2) is None  # already served
    s.turn(0, 3)
    s.turn(255, 3)  # model 2 picked, which is served
    assert s.ok(3) is None
    s.turn(0, 3)  # model 3, the newest
    assert s.ok(3) == 3
    assert s.back(3) == 2 and s.picked(3) == 2
    assert s.back(3) == 3 and s.picked(5) == 5


def test_the_newest_model_is_served_between_rollouts_only():
    from training.live import Selector, newest_due

    sel = Selector()
    assert not newest_due(sel, 0, busy=False, rollout=False)  # no model yet
    assert newest_due(sel, 1, busy=False, rollout=False)  # the first: started at once
    sel.ok(1)
    assert not newest_due(sel, 1, busy=False, rollout=False)  # already served
    assert not newest_due(sel, 2, busy=False, rollout=True)  # a rollout keeps its model
    assert not newest_due(sel, 2, busy=True, rollout=False)  # one load or swap at a time
    assert newest_due(sel, 2, busy=False, rollout=False)  # swapped in after the rollout
    sel.turn(10, 2)
    sel.turn(9, 2)  # the wheel turned back to model 1: what is picked is served, not the newest
    assert not newest_due(sel, 2, busy=False, rollout=False)
