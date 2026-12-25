import csv
import json
import os
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
OUT_DIR = os.path.join(ROOT, "outputs")


def main():

    assert not os.path.exists(os.path.join(ROOT, "Bao_Cao_Cuoi_Ky_Cyber_Resilience_DDoS.docx")), (
        "Stage-4 Word report should not be created under Option 1 yet!"
    )

    for req_file in ("cic2017_http_calibration.json", "live_api_resilience_summary.csv", "live_api_timeseries.json", "manifest.json"):
        assert os.path.exists(os.path.join(OUT_DIR, req_file)), f"Missing Stage-3 output: {req_file}"

    with open(os.path.join(OUT_DIR, "live_api_timeseries.json"), "r", encoding="utf-8") as f:
        ts = json.load(f)
    for mk in ("no_defense", "static_rate_limit", "ai_cube_4phase"):
        assert len(ts[mk]["runs"]) == 3, f"Expected 3 seeds for {mk}"
        for run in ts[mk]["runs"]:
            assert run["total_benign_requests"] > 500, f"Too few live HTTP benign requests: {run['total_benign_requests']}"

    with open(os.path.join(OUT_DIR, "live_api_resilience_summary.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nd = next(r for r in rows if r["mode_key"] == "no_defense")
    st = next(r for r in rows if r["mode_key"] == "static_rate_limit")
    ai = next(r for r in rows if r["mode_key"] == "ai_cube_4phase")

    assert float(ai["Q_min_w1_mean"]) > float(nd["Q_min_w1_mean"]), "With AI Q_min W1 <= No Defense!"
    assert float(ai["Q_min_w1_mean"]) > float(st["Q_min_w1_mean"]), "With AI Q_min W1 <= Static Rate-Limit!"
    assert float(ai["Q_min_w2_mean"]) > float(nd["Q_min_w2_mean"]), "With AI Q_min W2 <= No Defense!"
    assert float(ai["Q_min_w2_mean"]) > float(st["Q_min_w2_mean"]), "With AI Q_min W2 <= Static Rate-Limit!"
    assert float(ai["R_tot_mean"]) > float(nd["R_tot_mean"]), "With AI R_total <= No Defense!"
    assert float(ai["R_tot_mean"]) > float(st["R_tot_mean"]), "With AI R_total <= Static Rate-Limit!"
    assert float(ai["P95_ms_mean"]) < float(nd["P95_ms_mean"]), "With AI P95 latency >= No Defense!"
    assert float(ai["P95_ms_mean"]) < float(st["P95_ms_mean"]), "With AI P95 latency >= Static Rate-Limit!"
    assert float(ai["Delta_R_mean"]) > 0.0, f"With AI Delta_R must be > 0, got {ai['Delta_R_mean']}"
    assert float(ai["Q_min_w2_mean"]) > float(ai["Q_min_w1_mean"]), "With AI Q_min W2 must exceed W1 after Adapt!"
    assert float(st["FPR_mean"]) > float(ai["FPR_mean"]), "Static Rate-Limit should have higher FPR on benign burst than With AI!"

    print("ALL_STAGE3_LIVE_API_CHECKS_PASSED")


if __name__ == "__main__":
    main()
