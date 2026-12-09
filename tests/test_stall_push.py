import numpy as np
import pytest

from inference.stall_push import StallPush


def run(push, t0, t1, arm_z, plan_offset, rate=25):
    """Feed heights and plans from t0 to t1: the arm at arm_z(t), each plan plan offset by plan_offset (m, negative below)."""
    out = []
    for t in np.arange(t0, t1, 1 / rate):
        push.observe(t, arm_z(t))
        plan_t = t + np.arange(31) * 0.04
        out.append(push.update(t, plan_t, np.full(31, arm_z(t) + plan_offset)))
    return np.array(out)


def test_stalled_short_of_the_plan_ramps_to_the_cap():
    push = StallPush(cap=0.06, ramp=2.0)
    out = run(push, 0, 4, lambda t: -0.05, -0.02)  # plan 2 cm below a brush that does not move
    assert push.mode == 'stalled' and out[-1] == pytest.approx(0.06)
    assert np.all(np.diff(out) >= 0) and np.argmax(out >= 0.06) / 25 < 0.4 + 0.4 + 2.0 + 0.1


def test_free_descent_that_keeps_up_never_pushes():
    push = StallPush(cap=0.06, ramp=2.0)
    out = run(push, 0, 3, lambda t: 0.10 - 0.05 * t, -0.02)  # arm descends at the 5 cm/s the plan asks for
    assert out.max() == 0.0 and push.mode == 'idle'


def test_moving_again_holds_then_no_intent_releases():
    push = StallPush(cap=0.06, ramp=2.0)
    run(push, 0, 1.5, lambda t: -0.05, -0.02)
    built = push.push
    assert built > 0
    out = run(push, 1.5, 2.5, lambda t: -0.05 - 0.05 * (t - 1.5), -0.02)  # the arm moves at the asked rate
    assert (
        push.mode == 'holding' and out[-1] >= built and np.ptp(out[-10:]) == 0.0
    )  # grows until it sees motion, then holds
    out = run(push, 2.5, 12, lambda t: -0.10, +0.0)  # the plan stops asking
    assert push.mode == 'idle' and out[-1] == 0.0


def test_upward_gap_is_no_intent():
    push = StallPush(cap=0.06, ramp=2.0)
    assert run(push, 0, 3, lambda t: -0.05, +0.03).max() == 0.0


def test_reset_clears_the_push():
    push = StallPush(cap=0.06, ramp=2.0)
    run(push, 0, 3, lambda t: -0.05, -0.02)
    push.reset()
    assert push.push == 0.0 and push.mode == 'idle' and not push.heights


@pytest.mark.parametrize('kw', [{'cap': 0.0, 'ramp': 2}, {'cap': 0.2, 'ramp': 2}, {'cap': 0.05, 'ramp': 0}])
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError, match='stall_push'):
        StallPush(**kw)
