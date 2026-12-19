import unittest
import json
from evaluate import DATA, iou, match, summarize


class Checks(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(iou([0,0,2,1], [0,0,1,1]), .5)
        self.assertEqual(iou([0,0,1,1], [1,1,2,2]), 0)

    def test_duplicate_and_cutoff(self):
        box = [0,0,10,10]
        hits, extra, missed = match(dict(truth=[box], predictions=[
            box+[.35], box+[.34], box+[.99]]))
        self.assertEqual(hits, [box+[.99]])
        self.assertEqual(extra, [box+[.35]])
        self.assertFalse(missed)

    def test_saved_results(self):
        cases = json.loads(DATA.read_text())["cases"]
        self.assertEqual(len(set((c["group"],c["id"]) for c in cases)), 160)
        rows = summarize(cases)
        self.assertEqual(rows["original"][:5], [100,1464,4,3,94])
        self.assertEqual(rows["list"], [30,57,192,123,0,3])
        self.assertEqual(rows["grid"], [30,180,60,0,0,60])
