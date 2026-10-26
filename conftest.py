"""Put the stage root on ``sys.path`` for the test suite.

The tests live in ``tests/`` but import the stage's top-level modules by name
(``common``, ``main``, the backends, ``quality``) — the same way they resolve
when the stage is run as its own package. pytest's default (prepend) import
mode would otherwise only add each test file's own directory, so this root
conftest inserts the stage directory once for the whole suite.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
