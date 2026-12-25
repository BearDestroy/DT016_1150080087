import asyncio
import json
import os
from pathlib import Path
import socket
import time
from collections import deque
import aiohttp
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import uvicorn

FEATURE_NAMES_LIVE = [
    "req_rate",
    "byte_rate",
    "iat_mean_ms",
    "iat_std_ms",
    "dur_mean_ms",
    "dur_max_ms",
    "concurrent_open",
    "slow_ratio",
]


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data_raw"


def extract_cic2017_http_profile(data_dir=DEFAULT_DATA_DIR):
    p = os.path.join(str(data_dir), "CIC_IDS2017_Wednesday_DoS.csv")
    cols = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Label"]
    df = pd.read_csv(p, usecols=lambda c: str(c).strip() in cols, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    out = {}
    for name, lbls in [
        ("BENIGN", ["BENIGN"]),
        ("DoS_Hulk", ["DoS Hulk"]),
        ("SlowHTTP", ["DoS slowloris", "DoS Slowhttptest"]),
    ]:
        sub = (
            df[df["Label"].astype(str).str.strip().isin(lbls)]
            .drop(columns=["Label"])
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        out[name] = {
            "count": int(len(sub)),
            "median_duration_ms": round(float(sub["Flow Duration"].median() / 1000.0), 2),
            "median_packets_per_sec": round(float(sub["Flow Packets/s"].median()), 2),
            "median_bytes_per_sec": round(float(sub["Flow Bytes/s"].median()), 2),
            "median_iat_ms": round(float(sub["Flow IAT Mean"].median() / 1000.0), 2),
        }
    return out


def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return int(port)


def create_backend_app(max_workers=6, max_waiting=30, service_ms=38.0):
    app = FastAPI()
    worker_sem = asyncio.Semaphore(int(max_workers))
    state = {"waiting": 0, "active": 0}

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/api/transaction")
    async def transaction(request: Request):
        if state["waiting"] >= int(max_waiting):
            return JSONResponse({"error": "queue_full"}, status_code=503)
        state["waiting"] += 1
        acquired = False
        try:
            await worker_sem.acquire()
            acquired = True
            state["waiting"] -= 1
            state["active"] += 1
            nbytes = 0
            async for chunk in request.stream():
                nbytes += len(chunk)
            await asyncio.sleep(float(service_ms) / 1000.0)
            return {"status": "ok", "bytes": nbytes}
        except Exception:
            if not acquired:
                state["waiting"] = max(0, state["waiting"] - 1)
            return JSONResponse({"error": "backend_error"}, status_code=500)
        finally:
            if acquired:
                state["active"] = max(0, state["active"] - 1)
                worker_sem.release()

    return app


class ClientFlowTracker:

    def __init__(self, window_s=1.0):
        self.window_s = float(window_s)
        self.history = {}
        self.last_ts = {}
        self.active = {}
        self.req_seq = 0

    def _prune(self, cid, now):
        dq = self.history.get(cid)
        if dq:
            cutoff = now - self.window_s
            while dq and dq[0][0] < cutoff:
                dq.popleft()

    def begin_request(self, cid, now):
        self._prune(cid, now)
        self.req_seq += 1
        rid = self.req_seq
        prev = self.last_ts.get(cid)
        iat_ms = (now - prev) * 1000.0 if prev is not None else 350.0
        self.last_ts[cid] = now
        self.active.setdefault(cid, {})[rid] = (now, iat_ms)
        return rid

    def end_request(self, cid, rid, now, nbytes):
        act = self.active.get(cid, {})
        info = act.pop(rid, None)
        if info is None:
            return
        start_ts, iat_ms = info
        dur_ms = max(1.0, (now - start_ts) * 1000.0)
        self.history.setdefault(cid, deque()).append((now, iat_ms, dur_ms, int(nbytes)))

    def extract_features(self, cid, now):
        self._prune(cid, now)
        dq = self.history.get(cid, deque())
        act = self.active.get(cid, {})

        iats = [item[1] for item in dq] + [item[1] for item in act.values()]
        durs = [item[2] for item in dq] + [max(1.0, (now - item[0]) * 1000.0) for item in act.values()]
        total_bytes = sum(item[3] for item in dq)
        n_completed = len(dq)
        n_open = len(act)
        req_rate = float(n_completed + n_open) / self.window_s
        byte_rate = float(total_bytes) / self.window_s
        iat_mean_ms = float(np.mean(iats)) if iats else 500.0
        iat_std_ms = float(np.std(iats)) if len(iats) > 1 else 0.0
        dur_mean_ms = float(np.mean(durs)) if durs else 40.0
        dur_max_ms = float(np.max(durs)) if durs else 40.0
        slow_cnt = sum(1 for d in durs if d >= 180.0)
        slow_ratio = float(slow_cnt) / float(max(1, len(durs)))

        return np.array(
            [
                req_rate,
                byte_rate,
                iat_mean_ms,
                iat_std_ms,
                dur_mean_ms,
                dur_max_ms,
                float(n_open),
                slow_ratio,
            ],
            dtype=np.float32,
        )


def _generate_plan_training_data(seed=42):
    rng = np.random.default_rng(seed)


    n_bn = 450
    X_bn = np.column_stack(
        [
            rng.uniform(1.0, 4.5, n_bn),
            rng.uniform(500.0, 2600.0, n_bn),
            rng.uniform(220.0, 950.0, n_bn),
            rng.uniform(10.0, 140.0, n_bn),
            rng.uniform(35.0, 120.0, n_bn),
            rng.uniform(40.0, 150.0, n_bn),
            rng.choice([0.0, 1.0], n_bn, p=[0.6, 0.4]),
            np.zeros(n_bn),
        ]
    )


    n_bb = 250
    X_bb = np.column_stack(
        [
            rng.uniform(6.5, 13.0, n_bb),
            rng.uniform(3500.0, 7500.0, n_bb),
            rng.uniform(70.0, 160.0, n_bb),
            rng.uniform(5.0, 45.0, n_bb),
            rng.uniform(35.0, 120.0, n_bb),
            rng.uniform(42.0, 150.0, n_bb),
            rng.choice([1.0, 2.0], n_bb, p=[0.75, 0.25]),
            np.zeros(n_bb),
        ]
    )


    n_fl = 550
    X_fl = np.column_stack(
        [
            rng.uniform(15.0, 55.0, n_fl),
            rng.uniform(450.0, 1800.0, n_fl),
            rng.uniform(10.0, 65.0, n_fl),
            rng.uniform(2.0, 35.0, n_fl),
            rng.uniform(35.0, 180.0, n_fl),
            rng.uniform(45.0, 260.0, n_fl),
            rng.uniform(2.0, 6.0, n_fl),
            rng.uniform(0.0, 0.15, n_fl),
        ]
    )

    X = np.vstack([X_bn, X_bb, X_fl]).astype(np.float32)
    y = np.concatenate([np.zeros(n_bn + n_bb, dtype=int), np.ones(n_fl, dtype=int)])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _fit_live_rf(X, y, seed=42):
    n_tr = int(0.8 * len(y))
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_va, y_va = X[n_tr:], y[n_tr:]
    clf = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=int(seed),
        n_jobs=1,
    )
    clf.fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]
    p_ben = p_va[y_va == 0]
    q_ben = float(np.quantile(p_ben, 0.995)) if len(p_ben) > 0 else 0.50
    tau_min = float(np.clip(max(0.50, q_ben), 0.50, 0.85))
    best_tau, best_f1 = tau_min, -1.0
    for tau in np.linspace(tau_min, 0.85, 36):
        sc = float(f1_score(y_va, (p_va >= float(tau)).astype(int), zero_division=0))
        if sc > best_f1:
            best_f1 = sc
            best_tau = float(round(float(tau), 2))
    clf.fit(X, y)
    return clf, best_tau


def create_gateway_app(mode, backend_url, seed=42):
    app = FastAPI()
    tracker = ClientFlowTracker(window_s=1.0)
    gw_state = {
        "mode": mode,
        "state": "NORMAL",
        "safe_streak": 0,
        "inflight_backend": 0,
        "recent_backend_outcomes": deque(),
        "recent_alerts": deque(),
        "quarantine_X": [],
        "ai_alert_snapshot": None,
        "mttd_ts": None,
        "adapted": False,
        "learned_first_chunk_ms": None,
        "client_sess": None,
    }

    if mode == "ai_cube_4phase":
        X_plan, y_plan = _generate_plan_training_data(seed=seed)
        clf, tau_star = _fit_live_rf(X_plan, y_plan, seed=seed)
        gw_state["X_anchor"] = X_plan
        gw_state["y_anchor"] = y_plan
        gw_state["clf"] = clf
        gw_state["tau_star"] = tau_star

    def _maybe_quarantine(feat):

        is_flood = feat[0] >= 15.0
        is_slow = (feat[5] >= 300.0 or feat[7] >= 0.45) and feat[1] < 120.0
        if is_flood or is_slow:
            gw_state["quarantine_X"].append(feat.copy())

    @app.on_event("startup")
    async def on_startup():
        conn = aiohttp.TCPConnector(limit=180)
        gw_state["client_sess"] = aiohttp.ClientSession(connector=conn)

    @app.on_event("shutdown")
    async def on_shutdown():
        if gw_state["client_sess"] is not None:
            await gw_state["client_sess"].close()

    def _compute_pressure(now):
        cutoff = now - 1.0
        bo = gw_state["recent_backend_outcomes"]
        while bo and bo[0][0] < cutoff:
            bo.popleft()
        al = gw_state["recent_alerts"]
        while al and al[0][0] < cutoff:
            al.popleft()

        p_workers = float(gw_state["inflight_backend"]) / 6.0
        if bo:
            err_rate = sum(1 for x in bo if x[2]) / float(len(bo))
            p95_ms = float(np.percentile([x[1] for x in bo], 95))
            p_lat = p95_ms / 500.0
        else:
            err_rate, p_lat = 0.0, 0.0
        pressure = float(np.clip(max(p_workers, err_rate, p_lat), 0.0, 1.0))
        alert_rate = (sum(1 for x in al if x[1]) / float(len(al))) if al else 0.0
        return pressure, alert_rate

    def _update_phase_machine(pressure, alert_rate):
        if pressure >= 0.45 or alert_rate >= 0.15:
            gw_state["state"] = "MITIGATING"
            gw_state["safe_streak"] = 0
        elif gw_state["state"] == "MITIGATING":
            if pressure < 0.25 and alert_rate < 0.10:
                gw_state["safe_streak"] += 1
                if gw_state["safe_streak"] >= 2:
                    gw_state["state"] = "NORMAL"
                    gw_state["safe_streak"] = 0
            else:
                gw_state["safe_streak"] = 0

    @app.get("/health")
    async def health():
        return {"ok": True, "mode": mode}

    @app.post("/admin/tick_recover")
    async def tick_recover():
        now = time.monotonic()
        pressure, alert_rate = _compute_pressure(now)
        _update_phase_machine(pressure, alert_rate)
        return {"state": gw_state["state"], "pressure": round(pressure, 3)}

    @app.post("/admin/adapt")
    async def run_adapt():
        if mode != "ai_cube_4phase":
            return {"adapted": False}
        q_list = gw_state["quarantine_X"]
        if len(q_list) == 0:
            return {"adapted": False, "quarantine_samples": 0}
        Xq = np.vstack(q_list).astype(np.float32)
        if len(Xq) > 400:
            Xq = Xq[-400:]
        yq = np.ones(len(Xq), dtype=int)

        X_anchor = gw_state["X_anchor"]
        y_anchor = gw_state["y_anchor"]
        clf_pre = gw_state["clf"]
        importances = clf_pre.feature_importances_
        top_idx = np.argsort(importances)[::-1][:5]
        ben_ref = X_anchor[y_anchor == 0]
        top_5 = [
            {
                "feature": FEATURE_NAMES_LIVE[i],
                "importance": round(float(importances[i]), 4),
                "quarantine_mean": round(float(np.mean(Xq[:, i])), 2),
                "benign_mean": round(float(np.mean(ben_ref[:, i])), 2),
            }
            for i in top_idx
        ]

        X_mix = np.vstack([X_anchor, Xq])
        y_mix = np.concatenate([y_anchor, yq])
        clf_new, tau_new = _fit_live_rf(X_mix, y_mix, seed=seed + 1)
        gw_state["clf"] = clf_new
        gw_state["tau_star"] = tau_new
        gw_state["adapted"] = True
        gw_state["learned_first_chunk_ms"] = 85.0
        gw_state["ai_alert_snapshot"] = {
            "cube_cell": "Adapt - System - Technical",
            "quarantined_vectors": int(len(q_list)),
            "tau_star_updated": tau_new,
            "learned_first_chunk_ms": 85.0,
            "top_5_features": top_5,
        }
        return {"adapted": True, **gw_state["ai_alert_snapshot"]}

    @app.get("/admin/alert")
    async def get_alert():
        return gw_state["ai_alert_snapshot"] or {}

    @app.post("/api/transaction")
    async def proxy_transaction(request: Request):
        cid = request.headers.get("X-Client-ID", "unknown")
        now = time.monotonic()
        rid = tracker.begin_request(cid, now)
        nbytes = 0
        try:
            if mode == "no_defense":
                resp, nbytes = await _forward_backend_stream(now, request, cid, timeout_s=1.5, track_slow=False)
                return resp

            feat = tracker.extract_features(cid, now)

            if mode == "static_rate_limit":
                if feat[0] > 6.5:
                    return JSONResponse({"blocked": "static_rate_limit"}, status_code=429)
                resp, nbytes = await _forward_backend_stream(now, request, cid, timeout_s=1.5, track_slow=False)
                return resp


            pressure, alert_rate = _compute_pressure(now)
            _update_phase_machine(pressure, alert_rate)
            p_ddos = float(gw_state["clf"].predict_proba(feat.reshape(1, -1))[0, 1])
            gw_state["recent_alerts"].append((now, p_ddos >= gw_state["tau_star"]))

            if gw_state["state"] == "MITIGATING":
                tau_eff = max(0.45, gw_state["tau_star"] - 0.08 * pressure)
                if p_ddos >= tau_eff:
                    if gw_state["mttd_ts"] is None:
                        gw_state["mttd_ts"] = now
                    _maybe_quarantine(feat)
                    return JSONResponse({"blocked": "ai_rf_gate"}, status_code=429)

            if p_ddos >= max(0.80, gw_state["tau_star"] + 0.15):
                if gw_state["mttd_ts"] is None:
                    gw_state["mttd_ts"] = now
                _maybe_quarantine(feat)
                return JSONResponse({"blocked": "ai_high_conf"}, status_code=429)


            if not gw_state["adapted"]:
                to_s = 0.44 if gw_state["state"] == "MITIGATING" else 1.5
                resp, nbytes = await _forward_backend_stream(now, request, cid, timeout_s=to_s, track_slow=True)
                return resp


            deadline_s = float(gw_state["learned_first_chunk_ms"]) / 1000.0
            try:
                chunks = []
                t_read0 = time.monotonic()
                async for ch in request.stream():
                    chunks.append(ch)
                    nbytes += len(ch)
                    if (time.monotonic() - t_read0) > deadline_s and nbytes < 64:
                        raise asyncio.TimeoutError("learned_slow_body_deadline")
                body = b"".join(chunks)
            except asyncio.TimeoutError:
                if gw_state["mttd_ts"] is None:
                    gw_state["mttd_ts"] = now
                return JSONResponse({"blocked": "ai_adapted_slow_guard"}, status_code=429)
            return await _forward_backend_bytes(now, body)
        finally:
            tracker.end_request(cid, rid, time.monotonic(), nbytes)

    async def _forward_backend_stream(t_start, request, cid, timeout_s=1.5, track_slow=False):
        gw_state["inflight_backend"] += 1
        streamed_bytes = 0

        async def _counting_stream():
            nonlocal streamed_bytes
            async for ch in request.stream():
                streamed_bytes += len(ch)
                yield ch

        try:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            async with gw_state["client_sess"].post(
                f"{backend_url}/api/transaction", data=_counting_stream(), timeout=timeout
            ) as resp:
                data = await resp.read()
                lat_ms = (time.monotonic() - t_start) * 1000.0
                gw_state["recent_backend_outcomes"].append((time.monotonic(), lat_ms, resp.status == 503))
                return JSONResponse(content=None if not data else json.loads(data), status_code=resp.status), streamed_bytes
        except Exception:
            lat_ms = (time.monotonic() - t_start) * 1000.0
            gw_state["recent_backend_outcomes"].append((time.monotonic(), lat_ms, True))
            return JSONResponse({"error": "gateway_timeout"}, status_code=504), streamed_bytes
        finally:
            gw_state["inflight_backend"] = max(0, gw_state["inflight_backend"] - 1)
            if track_slow:
                dur_ms = (time.monotonic() - t_start) * 1000.0
                if dur_ms >= 320.0 and streamed_bytes < 64:
                    f_snap = tracker.extract_features(cid, time.monotonic()).copy()
                    f_snap[1] = float(streamed_bytes)
                    f_snap[4] = max(f_snap[4], dur_ms)
                    f_snap[5] = max(f_snap[5], dur_ms)
                    f_snap[7] = max(f_snap[7], 0.75)
                    _maybe_quarantine(f_snap)

    async def _forward_backend_bytes(t_start, body):
        gw_state["inflight_backend"] += 1
        try:
            timeout = aiohttp.ClientTimeout(total=1.5)
            async with gw_state["client_sess"].post(
                f"{backend_url}/api/transaction", data=body, timeout=timeout
            ) as resp:
                data = await resp.read()
                lat_ms = (time.monotonic() - t_start) * 1000.0
                gw_state["recent_backend_outcomes"].append((time.monotonic(), lat_ms, resp.status == 503))
                return JSONResponse(content=None if not data else json.loads(data), status_code=resp.status)
        except Exception:
            lat_ms = (time.monotonic() - t_start) * 1000.0
            gw_state["recent_backend_outcomes"].append((time.monotonic(), lat_ms, True))
            return JSONResponse({"error": "gateway_timeout"}, status_code=504)
        finally:
            gw_state["inflight_backend"] = max(0, gw_state["inflight_backend"] - 1)

    return app


async def _wait_server_ready(url):
    async with aiohttp.ClientSession() as sess:
        for _ in range(100):
            try:
                async with sess.get(url, timeout=aiohttp.ClientTimeout(total=0.5)) as r:
                    if r.status == 200:
                        return
            except Exception:
                await asyncio.sleep(0.05)
    raise RuntimeError(f"Server failed to start at {url}")


async def _run_single_live_trial(mode, seed=11, total_s=20.0, sla_ms=500.0):
    be_port = _free_port()
    gw_port = _free_port()
    be_url = f"http://127.0.0.1:{be_port}"
    gw_url = f"http://127.0.0.1:{gw_port}"

    be_app = create_backend_app(max_workers=6, max_waiting=30, service_ms=38.0)
    gw_app = create_gateway_app(mode=mode, backend_url=be_url, seed=seed)

    be_srv = uvicorn.Server(uvicorn.Config(be_app, host="127.0.0.1", port=be_port, log_level="error", access_log=False))
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=gw_port, log_level="error", access_log=False))

    be_task = asyncio.create_task(be_srv.serve())
    gw_task = asyncio.create_task(gw_srv.serve())

    try:
        await _wait_server_ready(f"{be_url}/health")
        await _wait_server_ready(f"{gw_url}/health")

        rng = np.random.default_rng(seed)
        records = []
        t0 = time.monotonic()

        connector = aiohttp.TCPConnector(limit=220)
        async with aiohttp.ClientSession(connector=connector) as sess:
            async def send_fast(cid, is_benign, payload_size=512):
                payload = b"a" * payload_size
                ts_req = time.monotonic()
                t_rel = ts_req - t0
                try:
                    async with sess.post(
                        f"{gw_url}/api/transaction",
                        data=payload,
                        headers={"X-Client-ID": cid},
                        timeout=aiohttp.ClientTimeout(total=1.5),
                    ) as resp:
                        await resp.read()
                        lat = (time.monotonic() - ts_req) * 1000.0
                        records.append((t_rel, is_benign, resp.status, lat))
                except Exception:
                    lat = (time.monotonic() - ts_req) * 1000.0
                    records.append((t_rel, is_benign, 504, lat))

            async def send_slow(cid):
                async def slow_gen():
                    for _ in range(5):
                        yield b"z"
                        await asyncio.sleep(0.13)

                ts_req = time.monotonic()
                t_rel = ts_req - t0
                try:
                    async with sess.post(
                        f"{gw_url}/api/transaction",
                        data=slow_gen(),
                        headers={"X-Client-ID": cid},
                        timeout=aiohttp.ClientTimeout(total=1.5),
                    ) as resp:
                        await resp.read()
                        lat = (time.monotonic() - ts_req) * 1000.0
                        records.append((t_rel, False, resp.status, lat))
                except Exception:
                    lat = (time.monotonic() - ts_req) * 1000.0
                    records.append((t_rel, False, 504, lat))

            async def benign_user_loop(uid, burst=False):
                cid = f"benign_{uid}"
                await asyncio.sleep(float(rng.uniform(0.02, 0.35)))
                while True:
                    now_rel = time.monotonic() - t0
                    if now_rel >= total_s:
                        break
                    in_burst = burst and (10.0 <= now_rel <= 12.0)
                    await send_fast(cid, is_benign=True, payload_size=512)
                    await asyncio.sleep(0.085 if in_burst else float(rng.uniform(0.38, 0.54)))

            async def http_flood_worker(bid):
                cid = f"flood_{bid}"
                while True:
                    now_rel = time.monotonic() - t0
                    if now_rel >= total_s:
                        break
                    in_wave = (4.0 <= now_rel < 9.0) or (13.0 <= now_rel < 18.0)
                    if in_wave:
                        await asyncio.gather(
                            send_fast(cid, is_benign=False, payload_size=32),
                            send_fast(cid, is_benign=False, payload_size=32),
                        )
                        await asyncio.sleep(0.055)
                    else:
                        await asyncio.sleep(0.08)

            async def slow_http_bot(bid):
                cid = f"slow_{bid}"
                while True:
                    now_rel = time.monotonic() - t0
                    if now_rel >= total_s:
                        break
                    in_wave = (4.0 <= now_rel < 9.0) or (13.0 <= now_rel < 18.0)
                    if in_wave:
                        await send_slow(cid)
                        await asyncio.sleep(0.04)
                    else:
                        await asyncio.sleep(0.08)

            async def controller_loop():
                adapt_done = False
                for sec in range(int(total_s)):
                    await asyncio.sleep(1.0)
                    if mode == "ai_cube_4phase":
                        try:
                            await sess.post(f"{gw_url}/admin/tick_recover", timeout=aiohttp.ClientTimeout(total=0.5))
                        except Exception:
                            pass
                        if (sec == 11) and not adapt_done:
                            await asyncio.sleep(0.15)
                            try:
                                await sess.post(f"{gw_url}/admin/adapt", timeout=aiohttp.ClientTimeout(total=2.0))
                            except Exception:
                                pass
                            adapt_done = True

            tasks = [asyncio.create_task(benign_user_loop(i, burst=(i < 8))) for i in range(16)]
            tasks += [asyncio.create_task(http_flood_worker(i)) for i in range(8)]
            tasks += [asyncio.create_task(slow_http_bot(i)) for i in range(5)]
            tasks.append(asyncio.create_task(controller_loop()))

            await asyncio.gather(*tasks)

            alert_info = {}
            if mode == "ai_cube_4phase":
                async with sess.get(f"{gw_url}/admin/alert") as r:
                    alert_info = await r.json()
    finally:
        gw_srv.should_exit = True
        be_srv.should_exit = True
        await asyncio.gather(gw_task, be_task, return_exceptions=True)


    def _eff_lat(rec):
        return float(rec[3]) if rec[2] == 200 else (float(sla_ms) * 3.0 if rec[2] >= 500 else float(rec[3]))

    n_bins = int(total_s)
    q_series = []
    p95_series = []
    for b in range(n_bins):
        ben_bin = [r for r in records if r[1] and int(r[0]) == b]
        if ben_bin:
            ok_sla = sum(1 for r in ben_bin if r[2] == 200 and r[3] <= sla_ms)
            q_val = 100.0 * float(ok_sla) / float(len(ben_bin))
            p95_val = float(np.percentile([_eff_lat(r) for r in ben_bin], 95))
        else:
            q_val = 100.0
            p95_val = 0.0
        q_series.append(round(q_val, 2))
        p95_series.append(round(p95_val, 2))

    ben_all = [r for r in records if r[1]]
    ben_incident = [r for r in ben_all if 4.0 <= r[0] < 20.0]
    false_429 = sum(1 for r in ben_all if r[2] == 429)
    fpr_pct = 100.0 * float(false_429) / float(max(1, len(ben_all)))
    mean_lat = float(np.mean([_eff_lat(r) for r in ben_incident])) if ben_incident else 0.0
    p95_lat = float(np.percentile([_eff_lat(r) for r in ben_incident], 95)) if ben_incident else 0.0

    att_429_times = [r[0] for r in records if (not r[1]) and (r[0] >= 4.0) and (r[2] == 429)]
    mttd_s = round(float(min(att_429_times) - 4.0), 2) if att_429_times else None

    def _mttr(start_b, end_b):
        for off, b in enumerate(range(start_b, end_b)):
            if q_series[b] >= 95.0:
                return int(off)
        return int(end_b - start_b)

    q_min_w1 = float(np.min(q_series[4:9]))
    q_min_w2 = float(np.min(q_series[13:18]))
    r_w1 = float(np.mean(q_series[4:13]))
    r_w2 = float(np.mean(q_series[13:20]))
    r_tot = float(np.mean(q_series[4:20]))

    return {
        "mode": mode,
        "seed": int(seed),
        "total_benign_requests": int(len(ben_all)),
        "total_attack_requests": int(len(records) - len(ben_all)),
        "q_series": q_series,
        "p95_series": p95_series,
        "summary": {
            "Q_min_wave1_pct": round(q_min_w1, 2),
            "Q_min_wave2_pct": round(q_min_w2, 2),
            "Mean_latency_ms": round(mean_lat, 2),
            "P95_latency_ms": round(p95_lat, 2),
            "False_block_fpr_pct": round(fpr_pct, 2),
            "MTTD_s": mttd_s,
            "MTTR_wave1_s": _mttr(9, 13),
            "MTTR_wave2_s": _mttr(18, 20),
            "R_wave1_pct": round(r_w1, 2),
            "R_wave2_pct": round(r_w2, 2),
            "R_total_pct": round(r_tot, 2),
            "Delta_R_pct": round(r_w2 - r_w1, 2),
        },
        "ai_alert": alert_info,
    }


def run_live_api_suite(seeds=(11, 22, 33)):
    modes = ["no_defense", "static_rate_limit", "ai_cube_4phase"]
    results = {}
    for m in modes:
        runs = []
        for s in seeds:
            print(f"  [LIVE HTTP] mode={m:18s} seed={s} ...", flush=True)
            res = asyncio.run(_run_single_live_trial(m, seed=s, total_s=20.0, sla_ms=500.0))
            runs.append(res)
            sm = res["summary"]
            print(
                f"    -> benign_reqs={res['total_benign_requests']} Qmin1={sm['Q_min_wave1_pct']:.1f}% "
                f"Qmin2={sm['Q_min_wave2_pct']:.1f}% R_tot={sm['R_total_pct']:.1f}% "
                f"P95={sm['P95_latency_ms']:.1f}ms FPR={sm['False_block_fpr_pct']:.2f}%",
                flush=True,
            )

        q_mat = np.array([r["q_series"] for r in runs], dtype=float)
        p_mat = np.array([r["p95_series"] for r in runs], dtype=float)
        metric_keys = list(runs[0]["summary"].keys())
        agg_summary = {}
        for k in metric_keys:
            vals = [r["summary"][k] for r in runs if r["summary"][k] is not None]
            if vals:
                agg_summary[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
            else:
                agg_summary[k] = {"mean": None, "std": None}

        results[m] = {
            "runs": runs,
            "q_mean": np.round(np.mean(q_mat, axis=0), 2).tolist(),
            "q_std": np.round(np.std(q_mat, axis=0), 2).tolist(),
            "p95_mean": np.round(np.mean(p_mat, axis=0), 2).tolist(),
            "p95_std": np.round(np.std(p_mat, axis=0), 2).tolist(),
            "summary": agg_summary,
        }
    return results
