"""Exercise the parser without network access."""

import unittest
from unittest.mock import patch

import numpy as np

from fetch import DAY_MS, START_MS, day, parse


def records(*ms):
    return "".join(f"{i},1,1,1,1,{START_MS+t},False,True\n" for i, t in enumerate(ms)).encode()


class ParseTest(unittest.TestCase):
    def test_distinct_milliseconds(self):
        times, n = parse(records(2, 0, 1, 1, DAY_MS - 1), 1)
        self.assertEqual(n, 5)
        np.testing.assert_allclose(times, [0, 0.001, 0.002, 86399.999])

    def test_day_boundary(self):
        with self.assertRaises(ValueError):
            parse(records(DAY_MS), 1)
        times, _ = parse(records(DAY_MS), 2)
        self.assertEqual(times[0], 0)

    def test_empty_session(self):
        with self.assertRaises(ValueError):
            parse(b"", 1)

    @patch("fetch.download", side_effect=[b"changed", b"1234  file.zip"])
    def test_bad_archive(self, _):
        with self.assertRaisesRegex(ValueError, "Checksum"):
            day(1)
