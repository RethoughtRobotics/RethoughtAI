"""In-process policy checkpoint hot-swap over `cli.LOAD_TOPIC` with compatibility checking."""

import gc
import threading

# What a checkpoint must share with the serving one to replace it: everything the server and runtime depend on.
SAME = ('type', 'arms', 'grippers', 'poses', 'chunk_size', 'n_obs_steps', 'state_size', 'features')


def compatible(old, new):
    """None when `new` plans as `old` does, else what differs."""
    for name in SAME:
        if getattr(old, name, None) != getattr(new, name, None):
            return f'{name}: {getattr(old, name, None)!r} serving, {getattr(new, name, None)!r} offered'
    if getattr(old, 'image_shapes', None) != getattr(new, 'image_shapes', None):
        return 'camera shapes differ'
    return None


class Swap:
    """Replaces the policy of every server in `servers` (each with .policy and .replace(policy)) with `build(path)`
    for each path on `topic`, the newest only when several arrive while one builds; `announce(path)` once taken."""

    def __init__(self, node, topic, build, servers, announce):
        from std_msgs.msg import String

        self.node, self.build, self.servers, self.announce = node, build, servers, announce
        self._wanted, self._lock, self._wake = None, threading.Lock(), threading.Event()
        node.create_subscription(String, topic, self._on_path, 10)
        threading.Thread(target=self._run, daemon=True).start()

    def _on_path(self, msg):
        with self._lock:
            self._wanted = msg.data
        self._wake.set()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                path, self._wanted = self._wanted, None
            if path:
                self.take(path)

    def take(self, path):
        """Build `path` and swap it in; False when it could not be (logged)."""
        log = self.node.get_logger()
        try:
            new = self.build(path)
        except Exception as e:  # a half-written or missing checkpoint: keep serving
            log.error(f'not swapping to {path}: {type(e).__name__}: {e}')
            return False
        differs = next((d for s in self.servers if (d := compatible(s.policy, new))), None)
        if differs:
            log.error(f'not swapping to {path}: it plans differently ({differs}); restart the server for it')
            return False
        old = [s.policy for s in self.servers]
        for server in self.servers:
            server.replace(new)
        del old
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()  # the old weights' memory back to the device
        except Exception:  # noqa: S110  a CPU-only server
            pass
        self.announce(path)
        log.info(f'serving {path}')
        return True
