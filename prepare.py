"""Build the six chronological graph benchmarks from NetFlow v3 archives."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
TIME = "FLOW_START_MILLISECONDS"
UNSW = "NF-UNSW-NB15-v3.zip"
TON = "NF-ToN-IoT-v3.zip"
CIC = "NF-CSE-CIC-IDS2018-v3.zip"
BOT = "NF-BoT-IoT-v3.zip"

# Keep address and time fields out of the 42 input features.
# fmt: off
STAT_FEATURES = [
    "PROTOCOL",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]

# fmt: on
USE_COLS = [
    "FLOW_START_MILLISECONDS",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "Label",
    "Attack",
] + STAT_FEATURES


def signed_log1p(x):
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e12, 1e12)
    return np.sign(x) * np.log1p(np.abs(x))


def chunks(archive, columns=USE_COLS, size=500_000):
    with ZipFile(RAW / archive) as z:
        csv = next(n for n in z.namelist() if n.endswith(".csv") and "Features" not in n)
        with z.open(csv) as f:
            yield from pd.read_csv(f, usecols=columns, chunksize=size)


def save(name, windows, size):
    """Sort and split each window separately, then concatenate in window order."""
    frames, splits = [], []
    for window in windows:
        n = len(window) // size
        if n < 5:
            continue
        frames.append(window.sort_values(TIME, kind="mergesort").iloc[: n * size])
        train, val = round(n * 0.60), round(n * 0.15)
        splits.append(np.repeat([0, 1, 2], [train, val, n - train - val]))
    if not frames:
        raise ValueError(f"No usable windows for {name}. Check the NetFlow v3 archive.")
    df = pd.concat(frames, ignore_index=True)
    split = np.concatenate(splits).astype(np.int8)
    ips = np.concatenate([df[col].astype(str).values for col in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR")])
    src, dst = np.split(pd.factorize(ips, sort=False)[0].astype(np.int32), 2)
    x = df[STAT_FEATURES].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    np.savez_compressed(
        PROCESSED / f"{name}.npz",
        X=signed_log1p(x).astype(np.float32),
        src=src,
        dst=dst,
        y=df.Label.values.astype(np.int8),
        ts=df[TIME].values.astype(np.int64),
        split_per_graph=split,
        graph_size=np.int32(size),
    )
    print(f"{name}: train/val/test graphs {np.bincount(split).tolist()}", flush=True)


def timestamps(archive, labels):
    by_label = {label: [] for label in labels}
    for block in chunks(archive, [TIME, "Attack"], 1_000_000):
        for label, group in block.groupby("Attack", sort=False):
            if label in by_label:
                by_label[label].append(group[TIME].to_numpy())
    return {label: np.sort(np.concatenate(parts)) for label, parts in by_label.items() if parts}


def unsw():
    df = pd.concat(chunks(UNSW), ignore_index=True).sort_values(TIME, kind="mergesort")
    start = int(len(df) * 0.48)
    save("unsw_nb15", [df.iloc[start : start + 600_000]], 5000)


def ton():
    attacks = ["ddos", "xss", "password", "scanning", "injection", "dos", "Backdoor"]
    times = timestamps(TON, [*attacks, "Benign"])
    windows = {}
    cap = 36_000
    for attack in attacks:
        if attack not in times or len(times[attack]) < 2000:
            continue
        lo, hi = map(int, np.percentile(times[attack], [5, 95]))
        for label in (attack, "Benign"):
            count = times[label].searchsorted(hi, "right") - times[label].searchsorted(lo)
            windows[attack, label] = (lo, hi, max(1, count // cap))
    del times
    parts = {key: [] for key in windows}
    counts = dict.fromkeys(windows, 0)
    starts = np.linspace(6_500_000, 26_000_000, 12, dtype=int)
    blocks = []
    offset = 0
    for chunk in chunks(TON):
        # Cross-day uses intact blocks of the original, time-ordered CSV.
        for start in starts:
            if start < offset + len(chunk) and start + 50_000 > offset:
                blocks.append(chunk.iloc[max(0, start - offset) : start + 50_000 - offset].copy())
        offset += len(chunk)
        for key, (lo, hi, stride) in windows.items():
            remaining = cap - counts[key]
            if remaining:
                mask = chunk[TIME].between(lo, hi) & (chunk.Attack == key[1])
                rows = chunk[mask].iloc[::stride].iloc[:remaining]
                if len(rows):
                    parts[key].append(rows.copy())
                    counts[key] += len(rows)
    groups = [
        pd.concat(parts[a, a] + parts[a, "Benign"], ignore_index=True)
        for a in attacks
        if counts.get((a, a)) and counts[a, "Benign"] >= 3000
    ]
    save("ton_iot", groups, 4000)
    save("ton_iot_crossday", [pd.concat(blocks, ignore_index=True)], 5000)


def cic():
    attacks = [
        "DDOS_attack-HOIC",
        "FTP-BruteForce",
        "DDoS_attacks-LOIC-HTTP",
        "Bot",
        "SSH-Bruteforce",
        "DoS_attacks-Hulk",
        "DoS_attacks-SlowHTTPTest",
        "DoS_attacks-GoldenEye",
    ]
    infiltration = "Infilteration"  # Spelling in the source CSV.
    times = timestamps(CIC, [*attacks, infiltration])
    left, right = map(int, np.percentile(times[infiltration], [5, 95]))
    windows = {}
    for a in attacks:
        if a in times and len(times[a]) > 1000:
            t = times[a]
            mid = int(np.median(t))
            windows[a] = (max(t[0], mid - 600_000), min(t[-1], mid + 600_000))
    parts = {a: [] for a in windows}
    remaining = dict.fromkeys(windows, 80_000)
    stealth = []
    for chunk in chunks(CIC):
        benign = chunk.Attack == "Benign"
        # The benign sampling stride restarts at each CSV chunk.
        stealth.extend(
            [
                chunk[chunk.Attack == infiltration],
                chunk[benign & chunk[TIME].between(left, right)].iloc[::12].copy(),
            ]
        )
        for a, (lo, hi) in windows.items():
            if remaining[a]:
                mask = chunk[TIME].between(lo, hi) & ((chunk.Attack == a) | benign)
                rows = chunk[mask].iloc[: remaining[a]]
                parts[a].append(rows.copy())
                remaining[a] -= len(rows)
    groups = [pd.concat(rows, ignore_index=True) for rows in parts.values()]
    save("cic_ids2018", [g for g in groups if 0.02 <= g.Label.mean() <= 0.96], 4000)
    save("cic_infiltration", [pd.concat(stealth, ignore_index=True)], 5000)


def bot():
    stride = {"Benign": 1, "Theft": 1, "Reconnaissance": 25, "DoS": 300, "DDoS": 300}
    rows = []
    for chunk in chunks(BOT, size=1_000_000):
        for attack, step in stride.items():
            rows.append(chunk[chunk.Attack == attack].iloc[::step].copy())
    df = pd.concat(rows, ignore_index=True).drop_duplicates(
        [TIME, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "IN_BYTES", "OUT_BYTES", "Label"]
    )
    used = np.zeros(len(df), dtype=bool)
    phases = []
    for a in ("Reconnaissance", "DoS", "DDoS"):
        times = df.loc[df.Attack == a, TIME]
        # Keep original times and never reuse a flow across phases.
        mask = ~used & df[TIME].between(times.min(), times.max()) & df.Attack.isin([a, "Benign"])
        phases.append(df[mask])
        used |= mask.to_numpy()
    save("bot_iot_strict", phases, 2000)


if __name__ == "__main__":
    for archive in (UNSW, TON, CIC, BOT):
        if not (RAW / archive).is_file():
            raise SystemExit(f"Missing {RAW / archive}. See README.md for the download link.")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    unsw()
    ton()
    cic()
    bot()
