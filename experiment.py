"""Train two linear classifiers, freeze morning thresholds and audit later frames."""

import argparse
import base64
import csv
import json
import sqlite3
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from features import extract, parse_name, verified_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).parent
TARGET = 0.98
MIN_OFFERS = 50


def choose_threshold(y, scores, target=TARGET, min_offers=MIN_OFFERS):
    """Keep the most free stalls, breaking ties by precision and then lower cutoff."""
    y, scores = np.asarray(y), np.asarray(scores)
    best = None
    # A cutoff above 1 hides every stall if the morning sample fails the target.
    cutoff = 1.001
    for step in range(1, 1000):
        threshold = step / 1000
        shown = scores >= threshold
        offers = int(shown.sum())
        if offers < min_offers:
            continue
        correct = int(y[shown].sum())
        precision = correct / offers
        rank = (correct, precision)
        if precision >= target and (best is None or rank > best):
            best, cutoff = rank, threshold
    return cutoff


def save_query(db, destination, query):
    cur = db.execute(query)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([c[0] for c in cur.description])
        writer.writerows(cur)


def gallery(folder, out, db):
    examples = out / "examples"
    examples.mkdir(exist_ok=True)
    html = []
    with ZipFile(verified_file(folder, "CNRPark-Patches-150x150.zip")) as z:
        for slot in (16, 18, 40, 41):
            score, free, shown = db.execute(
                """
                SELECT score,free,shown FROM decisions WHERE model='mobilenet'
                AND policy='morning' AND hhmm='1610' AND slot=?""",
                (slot,),
            ).fetchone()
            if free:
                raise ValueError("Gallery label mismatch")
            raw = z.read(f"B/busy/20150708_1610_{slot}.jpg")
            (examples / f"{slot}.jpg").write_bytes(raw)
            src = base64.b64encode(raw).decode("ascii")
            decision = "Показано по ошибке" if shown else "Скрыто верно"
            style = "var(--red)" if shown else "var(--teal)"
            value = f"{score:.5f}".replace(".", ",")
            html.append(
                f'<div><img src="data:image/jpeg;base64,{src}" alt="Место {slot}, 16:10">'
                f'<b>№ {slot} · {value}</b><span style="color:{style}">{decision}</span></div>'
            )
    return "".join(html)


def write_reports(db, out, folder):
    save_query(db, out / "metrics.csv", "SELECT * FROM kpis ORDER BY split,model,policy")
    save_query(db, out / "frames.csv", "SELECT * FROM frames ORDER BY split,model,policy,hhmm")
    save_query(
        db,
        out / "slots.csv",
        """
        SELECT model,policy,slot,COUNT(*) AS n,SUM(free) AS available,
               SUM(shown) AS offers,SUM(shown*(1-free)) AS false_free,SUM(free*(1-shown)) AS missed
        FROM decisions WHERE split='test' GROUP BY model,policy,slot ORDER BY model,policy,slot""",
    )
    save_query(db, out / "scores.csv", "SELECT * FROM scores ORDER BY model,hhmm,slot")
    thresholds = dict(db.execute("SELECT model,threshold FROM policies WHERE policy='morning'"))
    points = db.execute("""
        SELECT a.hhmm,a.slot,a.free,a.score,b.score FROM scores a
        JOIN scores b USING (camera,day,hhmm,slot,split)
        WHERE a.model='mobilenet' AND b.model='texture' AND a.split='test'
        ORDER BY a.hhmm,a.slot""").fetchall()
    payload = json.dumps({"thresholds": thresholds, "rows": points}, separators=(",", ":"))
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    template = template.replace("__GALLERY__", gallery(folder, out, db))
    (out / "index.html").write_text(
        template.replace("__RESULTS__", payload), encoding="utf-8", newline="\n"
    )
    print((out / "metrics.csv").read_text(encoding="utf-8"))


def run(data, out, folder):
    out.mkdir(parents=True, exist_ok=True)
    metadata = [parse_name(path) for path in data["names"]]
    labels = np.array([row[4] for row in metadata])
    splits = np.array([row[5] for row in metadata])
    train = splits == "train"
    morning = splits == "calibration"
    afternoon = splits == "test"
    db = sqlite3.connect(":memory:")
    db.executescript((ROOT / "metrics.sql").read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        for model in ("texture", "mobilenet"):
            features = data[model].astype(np.float64)
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
            classifier.fit(features[train], labels[train])
            scores = np.zeros(len(labels))
            # Fix the cutoff before scoring the holdout. The gap stays out of both sets.
            scores[morning] = classifier.predict_proba(features[morning])[:, 1].round(7)
            threshold = choose_threshold(labels[morning], scores[morning])
            db.executemany(
                "INSERT INTO policies VALUES (?,?,?)",
                [(model, "default", 0.5), (model, "morning", threshold)],
            )
            scores[afternoon] = classifier.predict_proba(features[afternoon])[:, 1].round(7)
            db.executemany(
                "INSERT INTO scores VALUES (?,?,?,?,?,?,?,?)",
                [
                    (model, *metadata[i], float(scores[i]))
                    for i in np.flatnonzero(morning | afternoon)
                ],
            )
    write_reports(db, out, folder)
    return db


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=ROOT / "data", type=Path)
    parser.add_argument("--out", default=ROOT / "reports", type=Path)
    args = parser.parse_args()
    connection = run(extract(args.data), args.out, args.data)
    connection.close()
