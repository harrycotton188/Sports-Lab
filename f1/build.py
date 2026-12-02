"""Estimate how much of qualifying pace is the driver and how much is the car.

Data: TracingInsights RaceData (Ergast-format CSVs on GitHub), Q1 times. Model: for each driver in a race,
    -(Q1 gap to fastest, % of lap, centred on the race average) = car[team, season] + driver + noise
Car effects are separate per team and season. Driver effects are constant across
the window and shrunk by a ridge penalty chosen by cross-validation over races.
Drivers who change team are what separates driver from car. Intervals: bootstrap over races.
Positive = faster than average. Run:  python build.py   (or --selftest, no network)"""
import argparse, datetime as dt, json, pathlib, urllib.request, zipfile, numpy as np, pandas as pd

HERE = pathlib.Path(__file__).parent
LAM_CAR, LAM_GRID, MIN_RACES = .25, [1, 2, 4, 8, 16, 32], 20

URL = "https://github.com/TracingInsights/RaceData/releases/latest/download/data.zip"

def seconds(col):  # "1:26.572" -> 86.572; blanks stay NaN
    m = col.str.extract(r"^(\d+):(\d+\.\d+)$").astype(float)
    return m[0] * 60 + m[1]

def load(first, refresh=False):
    zpath = HERE / "cache" / "data.zip"; zpath.parent.mkdir(exist_ok=True)
    if refresh or not zpath.exists():
        print("downloading", URL); urllib.request.urlretrieve(URL, zpath)
    z = zipfile.ZipFile(zpath)
    rd = lambda n: pd.read_csv(z.open(n), na_values=["\\N", ""])
    q, r, d, c = rd("qualifying.csv"), rd("races.csv"), rd("drivers.csv"), rd("constructors.csv")
    df = (q.merge(r[["raceId", "year", "round"]], on="raceId")
           .merge(d[["driverId", "driverRef", "forename", "surname"]], on="driverId")
           .merge(c[["constructorId", "name"]].rename(columns={"name": "team"}), on="constructorId"))
    df = df[df.year >= first].copy(); df["t"] = seconds(df.q1); df = df.dropna(subset=["t"])
    df["gap"] = (df.t / df.groupby("raceId").t.transform("min") - 1) * 100
    df = df[df.gap < 7].copy()  # 107% rule drops wet/red-flag outliers
    df["race"] = df.year.astype(str) + "-" + df["round"].astype(str).str.zfill(2)
    df["driver"] = df.driverRef; df["name"] = df.forename + " " + df.surname
    return df[["race", "year", "driver", "name", "team", "gap"]]

def solve(X, y, lam_d, nc):
    lam = np.r_[np.full(nc, LAM_CAR), np.full(X.shape[1] - nc, lam_d)]
    return np.linalg.solve(X.T @ X + np.diag(lam), X.T @ y)

def fit_all(df, boots=200, seed=0):
    rng = np.random.default_rng(seed)
    df = df.sort_values("race").reset_index(drop=True)
    y = -(df.gap - df.groupby("race").gap.transform("mean")).to_numpy()
    cars = sorted(set(zip(df.team, df.year))); drivers = sorted(df.driver.unique()); nc = len(cars)
    ci = {c: i for i, c in enumerate(cars)}; di = {d: nc + i for i, d in enumerate(drivers)}
    X = np.zeros((len(df), nc + len(drivers))); rows = np.arange(len(df))
    X[rows, [ci[c] for c in zip(df.team, df.year)]] = 1; X[rows, [di[d] for d in df.driver]] = 1
    races = df.race.to_numpy(); ur = np.unique(races); idx = {r: np.flatnonzero(races == r) for r in ur}
    fold = np.array([dict(zip(ur, rng.integers(0, 5, len(ur))))[r] for r in races])
    def cv(lam):
        return sum(((y[fold == k] - X[fold == k] @ solve(X[fold != k], y[fold != k], lam, nc)) ** 2).sum() for k in range(5))
    lam = min(LAM_GRID, key=cv); b = solve(X, y, lam, nc)
    draws = [solve(X[s], y[s], lam, nc)[nc:] for s in
             (np.concatenate([idx[r] for r in rng.choice(ur, len(ur))]) for _ in range(boots))]
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    n = df.groupby("driver").size(); last = df.groupby("driver").last()
    return {"generated": dt.date.today().isoformat(), "seasons": [int(df.year.min()), int(df.year.max())],
            "latest": int(df.year.max()), "races": len(ur), "lambda": lam,
            "drivers": [dict(id=d, name=last.at[d, "name"], effect=round(b[di[d]], 3), lo=round(lo[i], 3), hi=round(hi[i], 3),
                             n=int(n[d]), last_year=int(last.at[d, "year"]), last_team=last.at[d, "team"])
                        for i, d in enumerate(drivers) if n[d] >= MIN_RACES],
            "cars": [dict(team=t, year=int(yr), effect=round(b[i], 3)) for i, (t, yr) in enumerate(cars)]}

def selftest():
    rng = np.random.default_rng(1); true = {f"d{i}": rng.normal(0, .25) for i in range(30)}; rows = []
    for yr in range(2018, 2026):
        car = {f"t{t}": rng.normal(0, 1) for t in range(10)}; seats = rng.permutation(list(true))[:20]
        for rnd in range(20):
            for k, d in enumerate(seats):
                rows.append(dict(race=f"{yr}-{rnd:02d}", year=yr, driver=d, name=d, team=f"t{k // 2}",
                                 gap=3 - car[f"t{k // 2}"] - true[d] + rng.normal(0, .5)))
    out = fit_all(pd.DataFrame(rows), boots=50)
    est = [x["effect"] for x in out["drivers"]]; tru = [true[x["id"]] for x in out["drivers"]]
    cover = np.mean([x["lo"] <= true[x["id"]] <= x["hi"] for x in out["drivers"]])
    print(f"lambda={out['lambda']}  corr(est,true)={np.corrcoef(est, tru)[0, 1]:.2f}  90% interval coverage={cover:.2f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--first", type=int, default=2018); ap.add_argument("--refresh", action="store_true"); a = ap.parse_args()
    if a.selftest: selftest()
    else:
        df = load(a.first, a.refresh)
        (HERE / "data").mkdir(exist_ok=True)
        (HERE / "data" / "f1.json").write_text(json.dumps(fit_all(df)))
        print("wrote data/f1.json from", df.race.nunique(), "sessions")
