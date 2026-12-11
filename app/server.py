from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Literal

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.pipeline import BeltSensePipeline


class AuditCorrectionRequest(BaseModel):
    line_id: str
    lane_id: str = "lane_0"
    delta: int
    reason: str


class UIModeRequest(BaseModel):
    mode: Literal["operator", "engineer"]


def snapshot_to_json(snap) -> dict[str, Any]:
    return {
        "frame_id": snap.frame_id,
        "timestamp_ns": snap.timestamp_ns,
        "belt": {
            "speed_mps": round(snap.belt_motion.speed_mps, 4),
            "velocity_mps": [round(float(x), 4) for x in snap.belt_motion.velocity_mps],
            "direction_deg": round(float(snap.belt_motion.direction_rad * 180.0 / 3.14159265), 1),
            "method": snap.belt_motion.method,
            "validity": snap.belt_motion.validity.value,
            "confidence": round(snap.belt_motion.confidence, 3),
            "observability_score": round(snap.belt_motion.observability_score, 3),
            "valid_features": snap.belt_motion.valid_features,
            "spatial_coverage": round(snap.belt_motion.spatial_coverage, 3),
            "fb_consistency_px": round(snap.belt_motion.fb_consistency_px, 3),
            "outlier_ratio": round(snap.belt_motion.outlier_ratio, 3),
            "estimator_agreement": round(snap.belt_motion.estimator_agreement, 3),
        },
        "camera": {
            "status": snap.camera_motion.status.value,
            "cumulative_shift_px": round(snap.camera_motion.cumulative_shift_px, 2),
            "vibration_rms_px": round(snap.camera_motion.vibration_rms_px, 2),
            "compensated": snap.camera_motion.is_compensated,
        },
        "counts": {
            "by_line": snap.total_counts_by_line,
            "by_lane": snap.total_counts_by_lane,
            "throughput_opm": round(snap.throughput_opm, 2),
            "mean_inter_object_time_s": (
                round(snap.mean_inter_object_time_s, 3) if snap.mean_inter_object_time_s is not None else None
            ),
        },
        "tracks": [
            {
                "track_id": t.track_id,
                "lifecycle": t.lifecycle.value,
                "validity": t.validity.value,
                "pos_c": [round(float(t.position_c[0]), 3), round(float(t.position_c[1]), 3)],
                "speed_mps": round(t.speed_mps, 3),
                "relative_speed_mps": round(t.relative_speed_mps, 3) if t.relative_speed_mps is not None else None,
                "size_m": [round(t.size_m[0], 3), round(t.size_m[1], 3)],
                "behavior": t.behavior_state.value,
                "ambiguous_group": t.ambiguous_group_ids,
                "confidence": round(t.confidence, 2),
            }
            for t in snap.tracks
        ],
        "behavior_events": [
            {
                "event_id": b.event_id,
                "track_id": b.track_id,
                "zone_id": b.zone_id,
                "behavior": b.behavior.value,
                "severity": b.severity.value,
                "confidence": round(b.confidence, 2),
                "evidence": b.evidence,
            }
            for b in snap.behavior_events
        ],
        "diagnostics": {
            "overall_status": snap.diagnostics.overall_status.value,
            "fps": round(snap.diagnostics.fps, 1),
            "latency_ms": round(snap.diagnostics.latency_ms, 2),
            "image_quality_score": round(snap.diagnostics.image_quality_score, 2),
            "blur_laplacian": round(snap.diagnostics.blur_laplacian, 1),
            "texture_score": round(snap.diagnostics.texture_score, 1),
            "occlusion_ratio": round(snap.diagnostics.occlusion_ratio, 2),
            "cpu_percent": round(snap.diagnostics.cpu_percent, 1),
            "memory_mb": round(snap.diagnostics.memory_mb, 1),
            "gpu_memory_mb": snap.diagnostics.gpu_memory_mb,
            "queue_drops": snap.diagnostics.capture_queue_drops,
            "jitter_ms": round(snap.diagnostics.timestamp_jitter_ms, 2),
            "calibration_version": snap.diagnostics.calibration_version,
            "warnings": snap.diagnostics.active_warnings,
        },
    }


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>BeltSense APEX — Industrial Conveyor Intelligence</title>
<style>
  :root { --bg: #0e1117; --card: #161b22; --border: #262c36; --fg: #e6edf3; --muted: #8b949e; --ok: #2ea043; --warn: #d29922; --bad: #f85149; --accent: #58a6ff; }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--fg); padding: 14px; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }
  .title { font-size: 18px; font-weight: 700; letter-spacing: 0.4px; }
  .controls button { background: var(--card); color: var(--fg); border: 1px solid var(--border); padding: 6px 12px; border-radius: 6px; cursor: pointer; margin-left: 6px; }
  .controls button.active { border-color: var(--accent); color: var(--accent); }
  .grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; color: var(--muted); }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
  .kpi { background: #10151d; border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }
  .VALID { background: rgba(46,160,67,0.2); color: #56d364; }
  .LOW_CONFIDENCE, .TRACK_AMBIGUOUS { background: rgba(210,153,34,0.2); color: #e3b341; }
  .UNKNOWN { background: rgba(139,148,158,0.2); color: #b1bac4; }
  .CAMERA_MOVED, .CALIBRATION_INVALID, .TRACK_LOST { background: rgba(248,81,73,0.2); color: #ff7b72; }
  img#feed { width: 100%; border-radius: 6px; border: 1px solid var(--border); background: #000; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .warn-item { font-size: 12px; color: #e3b341; margin: 3px 0; }
  .eng-only { display: block; }
  body.operator .eng-only { display: none; }
</style>
</head>
<body>
<header>
  <div class="title">BELTSENSE APEX <span style="font-size:12px;color:var(--muted);font-weight:400;">Physics-Aware Industrial Conveyor Intelligence</span></div>
  <div class="controls">
    <span id="overall-badge" class="badge UNKNOWN">INITIALIZING</span>
    <button id="btn-eng" class="active" onclick="setMode('engineer')">Engineer Mode</button>
    <button id="btn-op" onclick="setMode('operator')">Operator Mode</button>
  </div>
</header>

<div class="kpis">
  <div class="kpi"><div class="lbl">CONVEYOR SPEED</div><div class="val" id="kpi-belt">--</div></div>
  <div class="kpi"><div class="lbl">TOTAL COUNT</div><div class="val" id="kpi-count">0</div></div>
  <div class="kpi"><div class="lbl">THROUGHPUT (OBJ/MIN)</div><div class="val" id="kpi-opm">0.0</div></div>
  <div class="kpi"><div class="lbl">ACTIVE TRACKS / LATENCY</div><div class="val" id="kpi-sys">--</div></div>
</div>

<div class="grid">
  <div>
    <div class="card">
      <h3>Live Vision Feed</h3>
      <img id="feed" src="/video_feed" alt="Live Feed" />
    </div>
    <div class="card eng-only">
      <h3>Tracked Objects (Metric F_C Frame)</h3>
      <table>
        <thead><tr><th>ID</th><th>State</th><th>Speed (m/s)</th><th>Rel Speed</th><th>Size (m)</th><th>Behavior</th><th>Validity</th></tr></thead>
        <tbody id="tracks-body"></tbody>
      </table>
    </div>
  </div>
  <div>
    <div class="card">
      <h3>Behavior Alerts & Diagnostics</h3>
      <div id="warnings-box"></div>
      <div id="alerts-box" style="margin-top:8px;"></div>
    </div>
    <div class="card">
      <h3>Counting Lines & Lanes</h3>
      <div id="counts-box" style="font-size:13px;"></div>
    </div>
    <div class="card eng-only">
      <h3>Observability & System Health</h3>
      <div id="diag-box" style="font-size:12px;line-height:1.6;"></div>
    </div>
  </div>
</div>

<script>
async function setMode(m) {
  document.body.className = (m === 'operator') ? 'operator' : '';
  document.getElementById('btn-eng').classList.toggle('active', m === 'engineer');
  document.getElementById('btn-op').classList.toggle('active', m === 'operator');
  await fetch('/api/mode', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({mode: m}) });
}

const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/telemetry');
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  const st = d.diagnostics.overall_status;
  const badge = document.getElementById('overall-badge');
  badge.textContent = st;
  badge.className = 'badge ' + st;

  document.getElementById('kpi-belt').textContent = (d.belt.validity === 'UNKNOWN') ? 'UNKNOWN' : (d.belt.speed_mps.toFixed(3) + ' m/s');
  const tot = Object.values(d.counts.by_line).reduce((a,b)=>a+b, 0);
  document.getElementById('kpi-count').textContent = tot;
  document.getElementById('kpi-opm').textContent = d.counts.throughput_opm.toFixed(1);
  document.getElementById('kpi-sys').textContent = d.tracks.length + ' / ' + d.diagnostics.latency_ms.toFixed(1) + 'ms';

  const tb = document.getElementById('tracks-body');
  tb.innerHTML = d.tracks.map(t => `<tr>
    <td>#${t.track_id}</td><td>${t.lifecycle}</td><td>${t.speed_mps.toFixed(3)}</td>
    <td>${t.relative_speed_mps === null ? '--' : t.relative_speed_mps.toFixed(3)}</td>
    <td>${t.size_m[0].toFixed(2)}x${t.size_m[1].toFixed(2)}</td>
    <td>${t.behavior}</td><td><span class="badge ${t.validity}">${t.validity}</span></td>
  </tr>`).join('');

  document.getElementById('warnings-box').innerHTML = d.diagnostics.warnings.length
    ? d.diagnostics.warnings.map(w => `<div class="warn-item">[WARN] ${w}</div>`).join('')
    : '<div style="color:#56d364;font-size:12px;">All sensors and estimators nominal</div>';

  document.getElementById('alerts-box').innerHTML = d.behavior_events.length
    ? d.behavior_events.map(b => `<div class="warn-item"><b>${b.severity}</b> ${b.behavior} (Track ${b.track_id ?? b.zone_id}, conf=${b.confidence})</div>`).join('')
    : '<div style="color:var(--muted);font-size:12px;">No active behaviour anomalies</div>';

  document.getElementById('counts-box').innerHTML =
    '<div><b>Lines:</b> ' + JSON.stringify(d.counts.by_line) + '</div>' +
    '<div><b>Lanes:</b> ' + JSON.stringify(d.counts.by_lane) + '</div>' +
    '<div><b>Mean Interval:</b> ' + (d.counts.mean_inter_object_time_s ?? '--') + ' s</div>';

  document.getElementById('diag-box').innerHTML =
    `Belt Method: <b>${d.belt.method}</b> (${d.belt.validity}, conf=${d.belt.confidence})<br/>` +
    `Features: ${d.belt.valid_features} | Cov: ${d.belt.spatial_coverage} | FB Err: ${d.belt.fb_consistency_px}px | Agreement: ${d.belt.estimator_agreement}<br/>` +
    `Camera Shift: ${d.camera.cumulative_shift_px}px | Vib RMS: ${d.camera.vibration_rms_px}px (${d.camera.status})<br/>` +
    `FPS: ${d.diagnostics.fps} | CPU: ${d.diagnostics.cpu_percent}% | RAM: ${d.diagnostics.memory_mb}MB | GPU Mem: ${d.diagnostics.gpu_memory_mb ?? 'N/A'}MB<br/>` +
    `Calib: ${d.diagnostics.calibration_version} | Queue Drops: ${d.diagnostics.queue_drops}`;
};
</script>
</body>
</html>
"""


def create_app(pipeline: BeltSensePipeline, auto_start_pipeline: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start_pipeline:
            pipeline.start_background()
        try:
            yield
        finally:
            if auto_start_pipeline:
                pipeline.stop()

    app = FastAPI(title="BeltSense APEX", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _DASHBOARD_HTML

    @app.get("/api/telemetry")
    async def get_telemetry() -> JSONResponse:
        snap = pipeline.get_latest_snapshot()
        if snap is None:
            return JSONResponse({"status": "warming_up"})
        return JSONResponse(snapshot_to_json(snap))

    @app.post("/api/mode")
    async def set_mode(req: UIModeRequest) -> JSONResponse:
        pipeline.set_ui_mode(req.mode)
        return JSONResponse({"mode": req.mode})

    @app.post("/api/counts/correct")
    async def correct_count(req: AuditCorrectionRequest) -> JSONResponse:
        ev = pipeline.counting.apply_audit_correction(
            line_id=req.line_id,
            lane_id=req.lane_id,
            delta=req.delta,
            reason=req.reason,
            timestamp_ns=pipeline.clock.now_ns(),
        )
        return JSONResponse({"event_id": ev.event_id, "counts_by_line": pipeline.counting.counts_by_line})

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        async def _mjpeg():
            while True:
                snap = pipeline.get_latest_snapshot()
                if snap is not None and snap.annotated_frame is not None:
                    ok, jpg = cv2.imencode(".jpg", snap.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                            + jpg.tobytes()
                            + b"\r\n"
                        )
                await asyncio.sleep(0.033)

        return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        last_fid = -1
        try:
            while True:
                snap = pipeline.get_latest_snapshot()
                if snap is not None and snap.frame_id != last_fid:
                    last_fid = snap.frame_id
                    await ws.send_json(snapshot_to_json(snap))
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass

    return app
