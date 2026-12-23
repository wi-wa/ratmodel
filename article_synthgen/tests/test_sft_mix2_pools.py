from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_sft_mix1_pools import comment_tree, longest_chain
from build_sft_mix2_pools import extra_paths


class ExtraBranchesTest(unittest.TestCase):
    def test_shared_prefix_ties_and_negative_subtrees(self):
        # r/a/b/c/d is reserved. The two r/a/q leaves share q, so only the
        # longer-text one contributes two new comments. r/w/u ends at u.
        edges = [('r', None), ('a', 'r'), ('b', 'a'), ('c', 'b'), ('d', 'c'),
                 ('q', 'a'), ('x', 'q'), ('verbose', 'q'), ('w', 'r'), ('u', 'w'),
                 ('n', 'u'), ('hidden', 'n'), ('also_hidden', 'hidden')]
        row = {'comments': [{'id': cid, 'parent_id': parent, 'body': cid,
                             'karma': -1 if cid == 'n' else 0} for cid, parent in edges]}
        result = [([c['id'] for c in chain], start) for chain, start in extra_paths(row)]
        self.assertEqual(result, [(['r', 'a', 'q', 'verbose'], 2), (['r', 'w', 'u'], 1)])

    def test_exact_tie_reserves_first_path_in_input_order(self):
        edges = [('r', None), ('b', 'r'), ('y', 'b'), ('a', 'r'), ('x', 'a')]
        row = {'comments': [{'id': c, 'parent_id': p, 'body': c} for c, p in edges]}
        tree = comment_tree(row, threads=True)
        self.assertEqual([c['id'] for c in longest_chain(tree[None][0], tree)], ['r', 'b', 'y'])
        self.assertEqual([([c['id'] for c in path], n) for path, n in extra_paths(row)],
                         [(['r', 'a', 'x'], 1)])
