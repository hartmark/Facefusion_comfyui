"""Bounded cache of exact model inputs and raw classifier outputs.

Policy/threshold decisions remain in upstream FaceFusion and run on every call.
Session identity is part of the key; replacing a model cannot reuse old scores.
"""
import hashlib
import threading
from collections import OrderedDict

import numpy as np


class RawScoreCache:
    def __init__(self, capacity=6):
        if capacity < 0: raise ValueError('Cache capacity must be nonnegative')
        self.capacity = capacity
        self.values = OrderedDict()
        self.lock = threading.Lock()

    def clear(self):
        with self.lock:
            self.values.clear()

    def run(self, session, model_name, frame, forward):
        array = np.ascontiguousarray(frame)
        key = (session, model_name, array.shape, array.dtype.str,
               hashlib.sha256(array.tobytes()).digest())
        with self.lock:
            if key in self.values:
                self.values.move_to_end(key)
                return self.values[key].copy()
            output = np.asarray(forward()).copy()
            self.values[key] = output
            while len(self.values) > self.capacity:
                self.values.popitem(last=False)
            return output.copy()
