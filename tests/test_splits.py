import unittest
from trace_base.data_split import choose_validation, connected_groups


class FamilySplitTests(unittest.TestCase):
    def test_transitive_family_cannot_cross_validation(self):
        groups = connected_groups({'0': {'user:a'}, '1': {'user:a', 'order:b'}, '2': {'order:b'}, '3': {'other'}})
        self.assertEqual(sorted(map(len, groups)), [1, 3])
        self.assertEqual(choose_validation(groups, 3, 17), ['0', '1', '2'])

    def test_impossible_exact_size_is_not_silently_relaxed(self):
        with self.assertRaisesRegex(ValueError, 'protocol revision'):
            choose_validation([['0', '1'], ['2', '3']], 3, 17)
