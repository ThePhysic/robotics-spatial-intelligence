"""Bounded online RGB-D association. The color timestamp defines the pose time."""


class PairBuffer:
    def __init__(self, tolerance_ns=0, capacity=8):
        if tolerance_ns < 0 or capacity < 1:
            raise ValueError("invalid pair buffer configuration")
        self.tolerance = tolerance_ns
        self.capacity = capacity
        self.streams = {"rgb": {}, "depth": {}}
        self.dropped = 0
        self.last = -1
        self.last_depth = -1

    def advance(self, timestamp):
        self.last = max(self.last, timestamp)
        for kind, stream in self.streams.items():
            oldest = (
                self.last
                if kind == "rgb"
                else max(self.last_depth, self.last - self.tolerance)
            )
            stale = [t for t in stream if t <= oldest]
            for t in stale:
                del stream[t]
            self.dropped += len(stale)

    def push(self, kind, t, payload):
        source = self.streams[kind]
        other = self.streams["depth" if kind == "rgb" else "rgb"]
        oldest = (
            self.last
            if kind == "rgb"
            else max(self.last_depth, self.last - self.tolerance)
        )
        if t < 0 or t <= oldest or t in source:
            self.dropped += 1
            return None
        source[t] = payload
        available = [
            v
            for v in other
            if abs(v - t) <= self.tolerance and (kind == "rgb" or v > self.last)
        ]
        if available:
            v = min(available, key=lambda v: (abs(v - t), v))
            rgb, depth = (t, v) if kind == "rgb" else (v, t)
            pair = (
                rgb,
                depth - rgb,
                self.streams["rgb"].pop(rgb),
                self.streams["depth"].pop(depth),
            )
            self.last_depth = depth
            self.advance(rgb)
            return pair
        if len(source) > self.capacity:
            del source[min(source)]
            self.dropped += 1
        return None
