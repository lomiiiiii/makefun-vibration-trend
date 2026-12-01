import json
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad(xs, med):
    return 1.4826 * median([abs(x - med) for x in xs])


def ols_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0, 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    num = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 1e-12:
        return 0.0, 0.0
    slope = num / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 1e-12:
        return slope, 0.0
    ss_res = sum((y - (my + slope * (t - mt))) ** 2 for t, y in zip(ts, ys))
    return slope, max(0.0, 1.0 - ss_res / ss_tot)


def classify(ts, vs):
    n = len(ts)
    span = ts[-1] - ts[0] if n >= 2 else 0.0
    if n < 8 or span < 5.0:
        return "insufficient_data", None

    b_len = max(5, min(200, n // 4))
    b_med = median(vs[:b_len])
    b_scale = max(mad(vs[:b_len], b_med), 0.02 * abs(b_med), 1e-6)

    z = [(v - b_med) / b_scale for v in vs]
    max_z = max(z)
    if max_z < 3.5:
        return "no_change", None

    t_len = max(3, min(200, n // 5))
    tail_z = (median(vs[n - t_len :]) - b_med) / b_scale

    onset_idx = None
    thresh_high = max(3.0, 0.25 * max_z)
    for i in range(max(1, b_len // 2), n):
        if z[i] >= thresh_high and ((i + 1 < n and z[i + 1] >= 2.0) or z[i] >= 5.0):
            onset_idx = i
            break
    if onset_idx is None:
        for i in range(1, n):
            if z[i] >= 3.0:
                onset_idx = i
                break
    if onset_idx is None:
        return "no_change", None

    ref_idx = onset_idx
    while ref_idx > 1 and z[ref_idx - 1] > 1.5:
        ref_idx -= 1
    if ref_idx > 0 and z[ref_idx] > 1.5 and z[ref_idx - 1] <= 1.5:
        frac = (1.5 - z[ref_idx - 1]) / max(z[ref_idx] - z[ref_idx - 1], 1e-9)
        onset_time = ts[ref_idx - 1] + frac * (ts[ref_idx] - ts[ref_idx - 1])
    else:
        onset_time = ts[ref_idx]
    onset_time = max(ts[0], min(ts[-1], float(onset_time)))

    if tail_z < 2.2 and max_z >= 4.0:
        return "spike_recovery", onset_time

    post_start = min(n - 3, ref_idx + max(1, (n - ref_idx) // 10))
    post_ts, post_vs = ts[post_start:], vs[post_start:]
    post_span = post_ts[-1] - post_ts[0] if len(post_ts) >= 2 else 0.0
    if len(post_vs) < 4 or post_span <= 1e-6:
        return ("sustained_rise" if tail_z >= 3.0 else "no_change"), onset_time

    slope, r2 = ols_slope(post_ts, post_vs)
    post_rise = slope * post_span
    mid = len(post_vs) // 2
    step_delta = median(post_vs[mid:]) - median(post_vs[:mid])

    if post_rise > 3.0 * b_scale and step_delta > 1.5 * b_scale and r2 > 0.35:
        return "sustained_rise", onset_time
    if tail_z >= 2.5:
        return "step_stable", onset_time
    return "spike_recovery", onset_time


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    try:
        os.chmod(out_dir, 0o755)
    except OSError:
        pass
    if not os.path.isdir(in_dir):
        return
    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".in"):
            continue
        with open(os.path.join(in_dir, fname), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset_time = classify(data["timestamps"], data["values"])
        out_path = os.path.join(out_dir, fname[:-3] + ".out")
        payload = {"label": label, "onset_time": round(onset_time, 6) if onset_time is not None else None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, separators=(",", ":")) + "\n")
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
