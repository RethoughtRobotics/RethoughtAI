"""StreamTail: stop waits for delayed image streams to pass the stop instant, within a limit."""

import threading
import time

from recorder.tail import StreamTail


def test_no_delayed_topics_returns_at_once():
    t0 = time.monotonic()
    assert StreamTail([]).wait_past(10) == []
    assert time.monotonic() - t0 < 0.05


def test_caught_up_returns_at_once():
    tail = StreamTail(['a'])
    tail.seen('a', 120)
    t0 = time.monotonic()
    assert tail.wait_past(100) == []
    assert time.monotonic() - t0 < 0.05


def test_waits_for_a_frame_at_or_after_stop():
    tail = StreamTail(['a', 'b'], limit=2.0)
    tail.seen('a', 50)
    tail.seen('b', 150)

    def late():
        time.sleep(0.2)
        tail.seen('a', 90)  # captured before stop: not enough
        time.sleep(0.1)
        tail.seen('a', 100)

    threading.Thread(target=late).start()
    t0 = time.monotonic()
    assert tail.wait_past(100) == []
    assert 0.25 < time.monotonic() - t0 < 1.0


def test_gives_up_after_limit_and_names_the_topic():
    tail = StreamTail(['a', 'b'], limit=0.2)
    tail.seen('b', 100)
    t0 = time.monotonic()
    assert tail.wait_past(100) == ['a']
    assert 0.15 < time.monotonic() - t0 < 0.5


def test_older_stamps_do_not_move_it_back():
    tail = StreamTail(['a'], limit=0.1)
    tail.seen('a', 200)
    tail.seen('a', 100)
    assert tail.wait_past(150) == []
