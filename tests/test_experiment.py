import csv
import sqlite3
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from experiment import choose_threshold
from features import parse_name, preprocess, split_for, texture
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(split_for("A", "1640"), "train")
        self.assertEqual(split_for("B", "1055"), "calibration")
        self.assertEqual(split_for("B", "1100"), "gap")
        self.assertEqual(split_for("B", "1155"), "gap")
        self.assertEqual(split_for("B", "1200"), "test")
        self.assertEqual(
            parse_name("B/busy/20150708_1610_40.jpg"), ("B", "20150708", "1610", 40, 0, "test")
        )

    def test_feature_shapes(self):
        img = Image.new("RGB", (150, 150), (255, 0, 0))
        self.assertEqual(texture(img).shape, (23,))
        self.assertEqual(preprocess(img).shape, (3, 224, 224))
        self.assertTrue(np.isfinite(preprocess(img)).all())

    def test_threshold_respects_minimum_and_ties(self):
        self.assertEqual(choose_threshold([0, 1, 1], [0.2, 0.4, 0.9], min_offers=2), 0.201)
        self.assertGreater(choose_threshold([0, 1], [1.0, 0.5], min_offers=1), 1)
        self.assertGreater(choose_threshold([1], [0.9]), 1)
        self.assertEqual(
            choose_threshold([0, 1, 1], [0.2, 0.4, 0.9], target=0.65, min_offers=2), 0.201
        )

    def test_sql_null_for_no_offers_and_no_free(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript((ROOT / "metrics.sql").read_text(encoding="utf-8"))
            db.execute("INSERT INTO policies VALUES ('m','p',0.5)")
            db.execute("INSERT INTO scores VALUES ('m','B','d','1200',1,0,'test',0.1)")
            self.assertEqual(
                db.execute("SELECT precision_free,recall_free FROM kpis").fetchone(), (None, None)
            )
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO scores SELECT * FROM scores")

    def test_published_results_match_predictions(self):
        def read(name):
            with (ROOT / "reports" / name).open(encoding="utf-8") as file:
                return list(csv.DictReader(file))

        scores = read("scores.csv")
        self.assertEqual(len(scores), 2 * (1855 + 3922))
        self.assertTrue(all(split_for(x["camera"], x["hhmm"]) == x["split"] for x in scores))
        metrics = read("metrics.csv")
        self.assertEqual(len(metrics), 8)
        for k in metrics:
            rows = [s for s in scores if s["model"] == k["model"] and s["split"] == k["split"]]
            self.assertEqual(len(rows), int(k["observations"]))
            self.assertEqual(len({(r["hhmm"], r["slot"]) for r in rows}), len(rows))
            y = np.array([int(r["free"]) for r in rows])
            prob = np.array([float(r["score"]) for r in rows])
            t = float(k["threshold"])
            if k["policy"] == "morning":
                cal = [
                    s for s in scores if s["model"] == k["model"] and s["split"] == "calibration"
                ]
                self.assertEqual(
                    choose_threshold(
                        [int(s["free"]) for s in cal], [float(s["score"]) for s in cal]
                    ),
                    t,
                )
            shown = prob >= t
            self.assertEqual(int(((y == 0) & shown).sum()), int(k["false_free"]))
            self.assertEqual(int(((y == 1) & ~shown).sum()), int(k["missed"]))
            self.assertAlmostEqual(y[shown].mean(), float(k["precision_free"]), places=6)
            self.assertAlmostEqual(shown[y == 1].mean(), float(k["recall_free"]), places=6)

    def test_case_study_matches_holdout(self):
        with (ROOT / "reports" / "scores.csv").open(encoding="utf-8") as file:
            offers = [
                row
                for row in csv.DictReader(file)
                if row["model"] == "mobilenet"
                and row["split"] == "test"
                and float(row["score"]) >= 0.998
            ]
        errors = [row for row in offers if row["free"] == "0"]
        counts = Counter(int(row["slot"]) for row in errors)
        self.assertEqual((len(offers), len(errors)), (244, 41))
        self.assertEqual(counts.most_common(3), [(40, 13), (18, 12), (41, 7)])
        self.assertEqual(sum(r["hhmm"] == "1610" for r in offers), 6)
        self.assertEqual({r["slot"] for r in errors if r["hhmm"] == "1610"}, {"18", "40", "41"})

    def test_html_report_is_self_contained(self):
        page = (ROOT / "reports" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("__RESULTS__", page)
        self.assertNotIn("__GALLERY__", page)
        self.assertEqual(page.count("data:image/jpeg;base64,"), 4)
        self.assertNotIn("<script src=", page)
