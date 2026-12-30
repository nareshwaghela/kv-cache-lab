import unittest
from lab import slots, PER_TOKEN, MIB


class TestBudget(unittest.TestCase):
    def test_token(self):
        self.assertEqual(PER_TOKEN, 57344)

    def test_full_window(self):
        self.assertEqual(32768 * PER_TOKEN, 1792 * MIB)

    def test_parallel(self):
        self.assertEqual(slots([8192, 8192]), 16384)

    def test_reuse(self):
        self.assertEqual(slots([8192, 8192], 6144) * PER_TOKEN, 560 * MIB)

    def test_unequal(self):
        self.assertEqual(slots([10, 20, 30], 5), 50)

    def test_invalid(self):
        for lengths, shared in [([],0), ([0],0), ([4],5), ([1],-1)]:
            with self.assertRaises(ValueError):
                slots(lengths, shared)
