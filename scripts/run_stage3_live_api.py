import csv
import json
import os
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone
import aiohttp
import fastapi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import uvicorn

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "src"))

from resilience_cube import extract_cic2017_http_profile, run_live_api_suite

OI_BLUE = "#0072B2"
OI_ORANGE = "#D55E00"
OI_AMBER = "#E69F00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#000000"
OI_GRAY = "#555555"


def plot_live_api_figure(suite, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax_q, ax_l) = plt.subplots(1, 2, figsize=(13.5, 6.4), dpi=160)
    t = np.arange(20)

    styles = [
        ("no_defense", "Trước AI: No Defense", OI_ORANGE, "--", "o"),
        ("static_rate_limit", "Trước AI: Static Rate-Limit", OI_AMBER, "-.", "s"),
        ("ai_cube_4phase", "Khi có AI: Random Forest + Cube 4 Pha", OI_BLUE, "-", "^"),
    ]

    for ax in (ax_q, ax_l):
        ax.axvspan(4, 8.8, color="#FEE2E2", alpha=0.55)
        ax.axvspan(13, 17.8, color="#FEE2E2", alpha=0.55)
        ax.axvspan(10.3, 11.7, color="#E0F2FE", alpha=0.65)
        ax.axvline(12.2, color=OI_PURPLE, linestyle=":", linewidth=2.0)
        ax.grid(True, linestyle="--", alpha=0.32, color=OI_GRAY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0, 19)
        ax.set_xlabel("Thời gian thực t (giây)", fontsize=10.5, color=OI_BLACK)

    for mk, lbl, color, ls, marker in styles:
        qm = np.asarray(suite[mk]["q_mean"])
        qs = np.asarray(suite[mk]["q_std"])
        pm = np.asarray(suite[mk]["p95_mean"])
        ps = np.asarray(suite[mk]["p95_std"])
        ax_q.plot(t, qm, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.2, label=lbl)
        ax_q.fill_between(t, np.clip(qm - qs, 0, 100), np.clip(qm + qs, 0, 100), color=color, alpha=0.14)
        ax_l.plot(t, pm, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.2)
        ax_l.fill_between(t, np.clip(pm - ps, 0, 1600), np.clip(pm + ps, 0, 1600), color=color, alpha=0.14)

    ax_q.axhline(95.0, color=OI_GREEN, linestyle="--", linewidth=1.2, alpha=0.8)
    ax_q.set_ylim(0, 108)
    ax_q.set_ylabel("Tỷ lệ phục vụ đạt SLA Q(t) (%)", fontsize=10.5, color=OI_BLACK)
    ax_q.set_title("Khả năng duy trì dịch vụ Q(t) (HTTP 200 <= 500 ms)", fontsize=11.3, fontweight="bold", color=OI_BLACK, pad=10)
    ax_q.text(6.4, 6.0, "Wave 1\n(Flood + SlowHTTP)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=OI_BLACK)
    ax_q.text(11.0, 6.0, "Burst\n+ Adapt", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=OI_PURPLE)
    ax_q.text(15.4, 6.0, "Wave 2\n(Sau Adapt)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=OI_BLACK)

    ax_l.axhline(500.0, color=OI_GREEN, linestyle="--", linewidth=1.4, label="Ngưỡng SLA = 500 ms")
    ax_l.set_ylim(0, 1620)
    ax_l.set_ylabel("Độ trễ phản hồi thực tế P95 (ms)", fontsize=10.5, color=OI_BLACK)
    ax_l.set_title("Độ trễ P95 của người dùng hợp lệ trên Socket HTTP", fontsize=11.3, fontweight="bold", color=OI_BLACK, pad=10)
    ax_l.text(18.7, 530.0, "Trần SLA = 500 ms", ha="right", fontsize=8.6, color=OI_GREEN, fontweight="bold")

    h1, l1 = ax_q.get_legend_handles_labels()
    h2, l2 = ax_l.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(
        "CHẶNG 3: THỰC NGHIỆM WEB API THẬT (FASTAPI + AIOHTTP) — TRƯỚC AI VÀ KHI CÓ AI (TB 3 SEEDS)",
        y=1.06,
        fontsize=12.6,
        fontweight="bold",
        color=OI_BLACK,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def write_stage3_markdown(calib, summary_rows, alert_sample, out_md_path):
    def g(mk):
        return next(r for r in summary_rows if r["mode_key"] == mk)

    nd = g("no_defense")
    st = g("static_rate_limit")
    ai = g("ai_cube_4phase")
    top5 = alert_sample.get("top_5_features", [])

    lines = [
        "# CHẶNG 3: THỰC NGHIỆM HỆ THỐNG WEB API THẬT & BẮN TẢI HTTP THẬT 4 PHA",
        "",
        "*Triển khai mô hình `Random Forest` vào cổng `AI Resilience Gateway` đứng trước máy chủ `FastAPI` thật, đo trực tiếp $Q(t)$ và độ trễ `ms` trên socket HTTP (`3 seeds: 11, 22, 33`).*",
        "",
        "---",
        "",
        "## PHẦN 1. THIẾT LẬP HỆ THỐNG API THẬT & HIỆU CHUẨN TẢI TỪ `CIC-IDS2017`",
        "",
        f"- **Hiệu chuẩn từ `CIC-IDS2017` (`Wednesday_DoS.csv` [5]):** Đo được trung vị thực tế của `{calib['BENIGN']['count']:,}` luồng `BENIGN` (`{calib['BENIGN']['median_duration_ms']} ms`), `{calib['DoS_Hulk']['count']:,}` luồng `DoS Hulk` và `{calib['SlowHTTP']['count']:,}` luồng `SlowHTTP` (`{calib['SlowHTTP']['median_bytes_per_sec']} bytes/s`).",
        "- **Kiến trúc Web API thật (`FastAPI + Uvicorn`):** Backend mở endpoint `POST /api/transaction` trên TCP cục bộ với `6` worker thật (`38 ms`/giao dịch) và hàng đợi tối đa `30`; luồng `SlowHTTP` rỉ byte trong `650 ms` làm ngâm worker thật.",
        "- **Cổng `AI Resilience Gateway` vận hành đúng 4 ô (`System – Technical` [1]):** Trích xuất `8` đặc trưng HTTP thời gian thực mỗi `1s`, nhúng `Random Forest` (`Plan`) -> lọc áp lực & ngắt kết nối chậm (`Absorb`) -> mở lại sau `2s` an toàn (`Recover`) -> xuất `AI Alert` & học mẫu cách ly (`Adapt`).",
        "",
        "**Bảng 1. Thông số hiệu chuẩn lưu lượng Web DoS trích trực tiếp từ `CIC-IDS2017` [5]**",
        "",
        "| Nhóm lưu lượng | Số luồng sạch | Trung vị thời lượng (`ms`) | Trung vị tốc độ (`pkt/s`) | Trung vị băng thông (`bytes/s`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| `BENIGN` (Nền sạch) | {calib['BENIGN']['count']:,} | {calib['BENIGN']['median_duration_ms']} | {calib['BENIGN']['median_packets_per_sec']} | {calib['BENIGN']['median_bytes_per_sec']} |",
        f"| `DoS Hulk` (HTTP Flood) | {calib['DoS_Hulk']['count']:,} | {calib['DoS_Hulk']['median_duration_ms']} | {calib['DoS_Hulk']['median_packets_per_sec']} | {calib['DoS_Hulk']['median_bytes_per_sec']} |",
        f"| `SlowHTTP` (`Slowloris / Slowhttptest`) | {calib['SlowHTTP']['count']:,} | {calib['SlowHTTP']['median_duration_ms']} | {calib['SlowHTTP']['median_packets_per_sec']} | {calib['SlowHTTP']['median_bytes_per_sec']} |",
        "",
        "---",
        "",
        "## PHẦN 2. KẾT QUẢ ĐỐI CHỨNG TRƯỚC AI VÀ KHI CÓ AI TRÊN SOCKET HTTP THẬT",
        "",
        f"- **Trước khi có AI (`No Defense` & `Static Rate-Limit`):** Bão `HTTP Flood + SlowHTTP` chiếm cứng `6` worker `FastAPI`, kéo đáy phục vụ đạt SLA (`<= 500 ms` [3, 4]) tụt xuống `{nd['Q_min_w1_mean']:.1f}%` (`No Defense`) và `{st['Q_min_w1_mean']:.1f}%` (`Static Rate-Limit`, đồng thời chặn nhầm `{st['FPR_mean']:.2f}%` request khách thật khi có nhịp tăng hợp lệ).",
        f"- **Khi có AI (`Random Forest + Cube 4 Pha`):** Ngay ở `Wave 1` (khi chưa học `SlowHTTP`), cơ chế `Absorb` giữ `Q_min = {ai['Q_min_w1_mean']:.1f}%` và `R_W1 = {ai['R_w1_mean']:.1f}%`; sau `Recover` (`MTTR = {ai['MTTR_w1_mean']:.1f}s`) và `Adapt`, `Wave 2` vọt lên `Q_min = {ai['Q_min_w2_mean']:.1f}%` (`+{ai['Delta_R_mean']:.1f}%` diện tích phục vụ `R`), độ trễ `P95` giảm sâu xuống `{ai['P95_ms_mean']:.1f} ms` và `FPR = {ai['FPR_mean']:.2f}%`.",
        "- **Đóng gói Báo cáo Word 7 mục (Chặng 4):** `[Chờ cập nhật sau khi triển khai thực nghiệm ở chặng tiếp theo]`.",
        "",
        "**Bảng 2. Đối sánh khả năng chống chịu trên Web API thật (`SLA = 500 ms`, Trung bình ± Độ lệch chuẩn qua `3 seeds`)**",
        "",
        "| Cấu hình vận hành | `Q_min` W1 (%) | `Q_min` W2 (%) | `R` W1 (%) | `R` W2 (%) | `R_total` (%) | `ΔR` (%) | `P95 Latency` (ms) | `FPR` (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Trước AI: `No Defense` | {nd['Q_min_w1_mean']:.1f} ± {nd['Q_min_w1_std']:.1f} | {nd['Q_min_w2_mean']:.1f} ± {nd['Q_min_w2_std']:.1f} | {nd['R_w1_mean']:.1f} | {nd['R_w2_mean']:.1f} | {nd['R_tot_mean']:.1f} ± {nd['R_tot_std']:.1f} | {nd['Delta_R_mean']:+.1f} | {nd['P95_ms_mean']:.1f} | {nd['FPR_mean']:.2f} |",
        f"| Trước AI: `Static Rate-Limit` | {st['Q_min_w1_mean']:.1f} ± {st['Q_min_w1_std']:.1f} | {st['Q_min_w2_mean']:.1f} ± {st['Q_min_w2_std']:.1f} | {st['R_w1_mean']:.1f} | {st['R_w2_mean']:.1f} | {st['R_tot_mean']:.1f} ± {st['R_tot_std']:.1f} | {st['Delta_R_mean']:+.1f} | {st['P95_ms_mean']:.1f} | {st['FPR_mean']:.2f} |",
        f"| **Khi có AI: `RF + Cube 4 Pha`** | **{ai['Q_min_w1_mean']:.1f} ± {ai['Q_min_w1_std']:.1f}** | **{ai['Q_min_w2_mean']:.1f} ± {ai['Q_min_w2_std']:.1f}** | **{ai['R_w1_mean']:.1f}** | **{ai['R_w2_mean']:.1f}** | **{ai['R_tot_mean']:.1f} ± {ai['R_tot_std']:.1f}** | **{ai['Delta_R_mean']:+.1f}** | **{ai['P95_ms_mean']:.1f}** | **{ai['FPR_mean']:.2f}** |",
        "",
        "![Hình 1. Đường cong Q(t) và độ trễ thực tế P95 (ms) trên hệ thống FastAPI sống.](reports/figures/fig_stage3_live_api_qt_latency.png)",
        "*Hình 1. Đường cong Q(t) và độ trễ thực tế P95 (ms) trên hệ thống FastAPI sống.*",
        "",
        "---",
        "",
        "## PHẦN 3. BẢN TIN `AI ALERT` SỐNG TẠI PHA `ADAPT`",
        "",
        f"- **Cảnh báo trích trực tiếp từ Gateway (`Wave 1`):** Hệ thống đã cách ly `{alert_sample.get('quarantined_vectors', 0)}` vector bất thường, cập nhật lại ngưỡng khóa $\\tau^* = {alert_sample.get('tau_star_updated', 0.5)}$ trước `Wave 2`.",
        "",
        "**Bảng 3. Top-5 đặc trưng HTTP thời gian thực trong bản tin `AI Alert` sống**",
        "",
        "| Thứ tự | Đặc trưng luồng HTTP | Trọng số RF [7] | TB luồng cách ly (Wave 1) | TB nền sạch |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ]

    for idx, item in enumerate(top5, start=1):
        lines.append(
            f"| {idx} | `{item['feature']}` | {item['importance']:.4f} | {item['quarantine_mean']} | {item['benign_mean']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## PHẦN 4. TÀI LIỆU THAM KHẢO (100% BÌNH DUYỆT CÓ DOI)",
            "",
            '[1] R. P. Hilger, "From cybersecurity to cyber resilience: a systemic and scalable approach for improving resilience and adaptive capacity," *Journal of Cybersecurity*, vol. 12, no. 1, pp. 1-10, 2026, doi: https://doi.org/10.1093/cybsec/tyag011.',
            '[2] I. Linkov, D. A. Eisenberg, K. Plourde, T. P. Seager, J. Allen, and A. Kott, "Resilience metrics for cyber systems," *Environment Systems and Decisions*, vol. 33, no. 4, pp. 471-476, 2013, doi: https://doi.org/10.1007/s10669-013-9485-y.',
            '[3] A. Kott and I. Linkov, "To Improve Cyber Resilience, Measure It," *IEEE Computer*, vol. 54, no. 2, pp. 80-85, 2021, doi: https://doi.org/10.1109/MC.2020.3038411.',
            '[4] J. Mirkovic, A. Hussain, S. Fahmy, P. Reiher, and R. K. Thomas, "Accurately Measuring Denial of Service in Simulation and Testbed Experiments," *IEEE Transactions on Dependable and Secure Computing*, vol. 6, no. 2, pp. 81-95, 2009, doi: https://doi.org/10.1109/TDSC.2008.73.',
            '[5] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *Proc. 4th Int. Conf. on Information Systems Security and Privacy (ICISSP)*, pp. 108-116, 2018, doi: https://doi.org/10.5220/0006639801080116.',
            '[6] J. L. Leevy and T. M. Khoshgoftaar, "A survey and analysis of intrusion detection models based on CSE-CIC-IDS2018 Big Data," *Journal of Big Data*, vol. 7, Art. 104, 2020, doi: https://doi.org/10.1186/s40537-020-00382-x.',
            '[7] I. Sharafaldin, A. H. Lashkari, S. Hakak, and A. A. Ghorbani, "Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy," *IEEE ICCST*, pp. 1-8, 2019, doi: https://doi.org/10.1109/CCST.2019.8888419.',
            '[8] L. D\'hooge, T. Wauters, B. Volckaert, and F. De Turck, "Inter-dataset generalization strength of supervised machine learning methods for intrusion detection," *Journal of Information Security and Applications*, vol. 54, Art. 102564, 2020, doi: https://doi.org/10.1016/j.jisa.2020.102564.',
            '[9] G. Apruzzese, L. Pajola, and M. Conti, "The Cross-Evaluation of Machine Learning-Based Network Intrusion Detection Systems," *IEEE Transactions on Network and Service Management*, vol. 19, no. 4, pp. 5152-5169, 2022, doi: https://doi.org/10.1109/TNSM.2022.3157344.',
            '[10] G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *2021 IEEE Security and Privacy Workshops (SPW)*, pp. 7-12, 2021, doi: https://doi.org/10.1109/SPW53761.2021.00009.',
            '[11] L. Liu, G. Engelen, T. Lynar, D. Essam, and W. Joosen, "Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," *2022 IEEE Conf. on Communications and Network Security (CNS)*, pp. 254-262, 2022, doi: https://doi.org/10.1109/CNS56114.2022.9947235.',
            '[12] M. Cantone, C. Marrocco, and A. Bria, "Machine Learning in Network Intrusion Detection: A Cross-Dataset Generalization Study," *IEEE Access*, vol. 12, pp. 144489-144508, 2024, doi: https://doi.org/10.1109/ACCESS.2024.3472907.',
        ]
    )
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    out_dir = os.path.join(ROOT, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    seeds = (11, 22, 33)

    print("[1/4] Extracting real HTTP/Web DoS calibration profile from CIC-IDS2017...", flush=True)
    calib = extract_cic2017_http_profile(os.path.join(ROOT, "data_raw"))
    with open(os.path.join(out_dir, "cic2017_http_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)

    print("[2/4] Running live FastAPI + AI Gateway + aiohttp HTTP load suite (3 modes x 3 seeds)...", flush=True)
    suite = run_live_api_suite(seeds=seeds)

    summary_rows = []
    for mk, lbl in [
        ("no_defense", "Before AI: No Defense"),
        ("static_rate_limit", "Before AI: Static Rate-Limit"),
        ("ai_cube_4phase", "With AI: Random Forest + Cube 4-Phase"),
    ]:
        sm = suite[mk]["summary"]
        summary_rows.append(
            {
                "mode_key": mk,
                "mode_label": lbl,
                "Q_min_w1_mean": sm["Q_min_wave1_pct"]["mean"],
                "Q_min_w1_std": sm["Q_min_wave1_pct"]["std"],
                "Q_min_w2_mean": sm["Q_min_wave2_pct"]["mean"],
                "Q_min_w2_std": sm["Q_min_wave2_pct"]["std"],
                "R_w1_mean": sm["R_wave1_pct"]["mean"],
                "R_w2_mean": sm["R_wave2_pct"]["mean"],
                "R_tot_mean": sm["R_total_pct"]["mean"],
                "R_tot_std": sm["R_total_pct"]["std"],
                "Delta_R_mean": sm["Delta_R_pct"]["mean"],
                "Mean_ms_mean": sm["Mean_latency_ms"]["mean"],
                "P95_ms_mean": sm["P95_latency_ms"]["mean"],
                "FPR_mean": sm["False_block_fpr_pct"]["mean"],
                "MTTD_s_mean": sm["MTTD_s"]["mean"],
                "MTTR_w1_mean": sm["MTTR_wave1_s"]["mean"],
                "MTTR_w2_mean": sm["MTTR_wave2_s"]["mean"],
            }
        )

    print("[3/4] Saving live API outputs and manifest...", flush=True)
    with open(os.path.join(out_dir, "live_api_resilience_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(os.path.join(out_dir, "live_api_timeseries.json"), "w", encoding="utf-8") as f:
        json.dump(suite, f, indent=2, ensure_ascii=False)

    alert_sample = suite["ai_cube_4phase"]["runs"][0]["ai_alert"]
    with open(os.path.join(out_dir, "live_ai_alert.json"), "w", encoding="utf-8") as f:
        json.dump(alert_sample, f, indent=2, ensure_ascii=False)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {
            "fastapi": fastapi.__version__,
            "uvicorn": uvicorn.__version__,
            "aiohttp": aiohttp.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "experiment_config": {
            "seeds": list(seeds),
            "backend_max_workers": 6,
            "backend_max_waiting": 30,
            "backend_service_ms": 38.0,
            "sla_ms": 500.0,
            "trial_duration_s": 20.0,
            "static_rate_limit_rps": 6.5,
            "cic2017_calibration": calib,
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("[4/4] Plotting live Q(t) & P95 Latency figure and writing Stage-3 summary...", flush=True)
    plot_live_api_figure(suite, os.path.join(ROOT, "reports", "figures", "fig_stage3_live_api_qt_latency.png"))
    write_stage3_markdown(calib, summary_rows, alert_sample, os.path.join(ROOT, "Chang_3_Thuc_Nghiem_API_That_4_Pha.md"))
    print("STAGE 3 LIVE API SUITE COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
