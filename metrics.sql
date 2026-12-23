-- One prediction per (model, camera, date, time, stall). Label 1 = free.
CREATE TABLE scores (
    model TEXT NOT NULL, camera TEXT NOT NULL, day TEXT NOT NULL, hhmm TEXT NOT NULL,
    slot INTEGER NOT NULL, free INTEGER NOT NULL CHECK (free IN (0,1)),
    split TEXT NOT NULL CHECK (split IN ('test','calibration')),
    score REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    PRIMARY KEY (model, camera, day, hhmm, slot)
);
CREATE TABLE policies (
    model TEXT, policy TEXT, threshold REAL NOT NULL,
    PRIMARY KEY (model, policy)
);
CREATE VIEW decisions AS
SELECT s.*, p.policy, p.threshold, CAST(s.score >= p.threshold AS INT) AS shown
FROM scores s JOIN policies p USING (model);

CREATE VIEW frames AS
SELECT model, policy, split, camera, day, hhmm, threshold,
       COUNT(*) AS n, SUM(free) AS available, SUM(shown) AS offers,
       SUM(shown * free) AS correct,
       SUM(shown * (1-free)) AS false_free,
       SUM((1-shown) * free) AS missed
FROM decisions GROUP BY model, policy, split, camera, day, hhmm, threshold;

CREATE VIEW kpis AS
SELECT model, policy, split, threshold, COUNT(*) AS frames, SUM(n) AS observations,
       SUM(available) AS available, SUM(offers) AS offers,
       SUM(false_free) AS false_free, SUM(missed) AS missed,
       ROUND(1.0 * SUM(correct) / NULLIF(SUM(offers),0),6) AS precision_free,
       ROUND(1.0 * SUM(correct) / NULLIF(SUM(available),0),6) AS recall_free,
       ROUND(AVG(ABS(offers - available)),4) AS mae_count,
       SUM(CASE WHEN false_free > 0 THEN 1 ELSE 0 END) AS frames_with_error
FROM frames GROUP BY model, policy, split, threshold;
