"""
Per-format lazy loading.

The app and the pre-match predictor used to load every format's models and datasets at
import -- ~9GB for the Flask app on a 7.7GB machine, even when only one format is ever looked
at. LazyByFormat is a read-only {format: value} mapping that builds each format's value the
first time it is asked for and keeps it, so memory tracks the formats actually used.

It is a drop-in for the old eager dicts: d[fmt], fmt in d and d.get(fmt, default) all work.
Two things to avoid, because they force a load:
  * iterating values (d.values(), d.items(), dict(d)) loads EVERY format;
  * d.get(fmt, d["t20"]) evaluates d["t20"] first -- write `d[fmt] if fmt in d else d["t20"]`.
"""
import threading
from collections.abc import Mapping
from typing import Callable, Iterable


class LazyByFormat(Mapping):
    def __init__(self, loader: Callable[[str], object], formats: Iterable[str], name: str = ""):
        self._loader = loader
        self._formats = tuple(formats)
        self._name = name
        self._values = {}
        self._lock = threading.RLock()  # the Flask dev server is threaded

    def __getitem__(self, fmt):
        if fmt not in self._formats:
            raise KeyError(fmt)
        if fmt not in self._values:
            with self._lock:
                if fmt not in self._values:  # another thread may have loaded it meanwhile
                    if self._name:
                        print(f"Loading {self._name} for {fmt} (first use)...", flush=True)
                    self._values[fmt] = self._loader(fmt)
        return self._values[fmt]

    def __contains__(self, fmt):
        return fmt in self._formats

    def __iter__(self):
        return iter(self._formats)

    def __len__(self):
        return len(self._formats)

    def loaded(self) -> list:
        """Formats whose value has actually been built so far."""
        return [f for f in self._formats if f in self._values]

    def __repr__(self):
        return f"LazyByFormat({self._name or 'unnamed'}, loaded={self.loaded()})"
