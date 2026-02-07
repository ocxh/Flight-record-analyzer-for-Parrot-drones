import json
from pathlib import Path
from bisect import bisect_left

import pandas as pd
from dash import Dash, html, dcc, Input, Output, State, no_update, callback_context
import dash_leaflet as dl

DEFAULT_ZOOM = 19
MAX_ZOOM = 23

LOG_PATH = Path("2025-12-02T081902+0900.json") # <--- Input your FlightDetail log file path here
ESRI_WORLD_IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

def load_log(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_df(j: dict) -> pd.DataFrame:
    headers = j.get("details_headers") or j.get("details_header") or []
    data = j.get("details_data") or []
    df = pd.DataFrame(data, columns=headers)

    for col in [
        "time",
        "battery_level", "altitude", "speed",
        "product_gps_latitude", "product_gps_longitude",
        "controller_gps_latitude", "controller_gps_longitude",
        "product_gps_available",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def valid_latlon(lat, lon) -> bool:
    if pd.isna(lat) or pd.isna(lon):
        return False
    if float(lat) == 500.0 and float(lon) == 500.0:
        return False
    return -90 <= float(lat) <= 90 and -180 <= float(lon) <= 180

def extract_track(df: pd.DataFrame, lat_col: str, lon_col: str, availability_col: str | None = None):
    cols = [c for c in ["time", lat_col, lon_col, "battery_level", "altitude", "speed", availability_col] if c and c in df.columns]
    sub = df[cols].copy()

    if availability_col and availability_col in sub.columns:
        sub = sub[(sub[availability_col].isna()) | (sub[availability_col] != 0)]

    sub = sub[sub.apply(lambda r: valid_latlon(r[lat_col], r[lon_col]), axis=1)]
    sub = sub.sort_values("time")

    sub = sub.loc[(sub[lat_col].shift() != sub[lat_col]) | (sub[lon_col].shift() != sub[lon_col])]

    points = sub[[lat_col, lon_col]].values.tolist()
    meta = sub[["time", "battery_level", "altitude", "speed"]].to_dict("records")
    times = sub["time"].tolist() if "time" in sub.columns else [None] * len(points)
    return points, meta, times

def fmt_time_ms(t):
    if t is None:
        return "-"
    try:
        ms = float(t)
        if pd.isna(ms):
            return "-"
        s = int(ms // 1000)
        mm, ss = s // 60, s % 60
        return f"{mm}m {ss}s ({int(ms)} ms)"
    except Exception:
        return str(t)

def nearest_index_by_time(sorted_times, t):
    if not sorted_times:
        return 0
    if t is None:
        return 0
    try:
        t = float(t)
    except Exception:
        return 0
    pos = bisect_left(sorted_times, t)
    if pos <= 0:
        return 0
    if pos >= len(sorted_times):
        return len(sorted_times) - 1
    before = sorted_times[pos - 1]
    after = sorted_times[pos]
    if abs(t - before) <= abs(after - t):
        return pos - 1
    return pos


j = load_log(LOG_PATH)
df = build_df(j)

base_info = {
    "date": j.get("date"),
    "flight_id": j.get("flight_id"),
    "product_name": j.get("product_name"),
    "product_model": j.get("product_model"),
    "product_serial": j.get("serial_number") or j.get("product_serial") or j.get("product_serial_number"),
    "software_version": j.get("software_version") or j.get("product_software_version"),
    "controller_model": j.get("controller_model"),
    "controller_serial": j.get("controller_serial") or j.get("controller_serial_number"),
    "app_version": j.get("app_version"),
    "run_time": j.get("run_time") or j.get("total_run_time"),
}

drone_points, drone_meta, drone_times = extract_track(
    df,
    lat_col="product_gps_latitude",
    lon_col="product_gps_longitude",
    availability_col="product_gps_available",
)

ctrl_points, ctrl_meta, ctrl_times = extract_track(
    df,
    lat_col="controller_gps_latitude",
    lon_col="controller_gps_longitude",
    availability_col=None,
)

def clean_times(points, meta, times):
    out_pts, out_meta, out_times = [], [], []
    for p, m, t in zip(points, meta, times):
        try:
            if t is None:
                continue
            tt = float(t)
            if pd.isna(tt):
                continue
        except Exception:
            continue
        out_pts.append(p)
        out_meta.append(m)
        out_times.append(float(t))
    return out_pts, out_meta, out_times

drone_points, drone_meta, drone_times = clean_times(drone_points, drone_meta, drone_times)
ctrl_points, ctrl_meta, ctrl_times = clean_times(ctrl_points, ctrl_meta, ctrl_times)

all_pts = drone_points + ctrl_points
center = all_pts[len(all_pts) // 2] if all_pts else [37.5, 127.0]

def info_box(kind: str, idx: int, meta: list[dict], times: list[float]):
    if not meta or idx < 0 or idx >= len(meta):
        return html.Div("No data", style={"color": "#777"})

    m = meta[idx]
    t = times[idx] if idx < len(times) else m.get("time")

    def fmt(v, digits=3):
        if v is None:
            return "-"
        try:
            if pd.isna(v):
                return "-"
            return f"{float(v):.{digits}f}"
        except Exception:
            return str(v)

    return html.Div(
        [
            html.Div(
                [
                    html.B("Selected track: "),
                    html.Span(kind, style={"fontWeight": 700}),
                    html.Span(f"  (index={idx})", style={"color": "#777", "marginLeft": "8px", "fontSize": "12px"}),
                ],
                style={"marginBottom": "8px"},
            ),
            html.Div(f"Time: {fmt_time_ms(t)}"),
            html.Div(f"Battery (%): {fmt(m.get('battery_level'), 0)}"),
            html.Div(f"Altitude (m): {fmt(m.get('altitude'), 3)}"),
            html.Div(f"Speed (m/s): {fmt(m.get('speed'), 3)}"),
        ],
        style={"padding": "10px", "border": "1px solid #e6e6e6", "borderRadius": "10px", "background": "#fff"},
    )

def base_info_box(info: dict):
    def v(x):
        return "-" if x in (None, "", []) else str(x)

    return html.Div(
        [
            html.Div(html.B("Flight log information"), style={"marginBottom": "8px"}),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "150px 1fr", "rowGap": "6px", "columnGap": "12px"},
                children=[
                    html.Div("Date"), html.Div(v(info.get("date"))),
                    html.Div("Flight ID"), html.Div(v(info.get("flight_id"))),
                    html.Div("Drone name"), html.Div(v(info.get("product_name"))),
                    html.Div("Drone model"), html.Div(v(info.get("product_model"))),
                    html.Div("Drone serial"), html.Div(v(info.get("product_serial"))),
                    html.Div("Drone software"), html.Div(v(info.get("software_version"))),
                    html.Div("Controller model"), html.Div(v(info.get("controller_model"))),
                    html.Div("Controller serial"), html.Div(v(info.get("controller_serial"))),
                    html.Div("App version"), html.Div(v(info.get("app_version"))),
                    html.Div("Run time"), html.Div(v(info.get("run_time"))),
                ],
            ),
        ],
        style={"padding": "10px", "border": "1px solid #e6e6e6", "borderRadius": "10px", "background": "#fff"},
    )

app = Dash(__name__)
app.title = "Parrot FreeFlight 6 Flight Log Viewer"

app.layout = html.Div(
    style={"height": "100vh", "display": "flex", "flexDirection": "column", "fontFamily": "system-ui"},
    children=[
        dcc.Store(id="selected-track", data="drone"),
        html.Div(
            style={"flex": "1", "minHeight": "60vh"},
            children=[
                dl.Map(
                    id="map",
                    center=center,
                    zoom=DEFAULT_ZOOM,
                    maxZoom=MAX_ZOOM,
                    zoomControl=True,
                    style={"width": "100%", "height": "100%"},
                    children=[
                        dl.TileLayer(url=ESRI_WORLD_IMAGERY, maxZoom=MAX_ZOOM),
                        dl.Polyline(id="drone-line", positions=drone_points, color="blue", weight=5, opacity=0.7),
                        dl.Polyline(id="ctrl-line", positions=ctrl_points, color="red", weight=5, opacity=0.7),
                        dl.Polyline(id="drone-trail", positions=[], color="blue", weight=6, opacity=0.95),
                        dl.Polyline(id="ctrl-trail", positions=[], color="red", weight=6, opacity=0.95),
                        dl.CircleMarker(id="drone-marker", center=center, radius=7, color="#111", fillOpacity=0.9),
                        dl.CircleMarker(id="ctrl-marker", center=center, radius=7, color="#111", fillOpacity=0.9),
                    ],
                )
            ],
        ),
        html.Div(
            style={"borderTop": "1px solid #ddd", "padding": "12px 14px", "background": "#fafafa"},
            children=[
                html.Div(
                    style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "center"},
                    children=[
                        html.Button("Drone (blue)", id="btn-drone"),
                        html.Button("Controller (red)", id="btn-ctrl"),
                        html.Button("Play", id="btn-play"),
                        html.Button("Pause", id="btn-pause"),
                        html.Span("Speed (ms/step):"),
                        dcc.Input(id="speed-ms", type="number", value=120, min=20, step=10, style={"width": "90px"}),
                        html.Span("Index:"),
                        dcc.Slider(
                            id="idx-slider",
                            min=0,
                            max=max(len(drone_points), 1) - 1,
                            step=1,
                            value=0,
                            tooltip={"placement": "bottom", "always_visible": False},
                            updatemode="drag",
                            marks=None,
                        ),
                    ],
                ),
                html.Div(
                    style={"marginTop": "10px", "display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px"},
                    children=[
                        html.Div(id="base-info-panel"),
                        html.Div(id="info-panel"),
                    ],
                ),
                dcc.Interval(id="tick", interval=120, n_intervals=0, disabled=True),
            ],
        ),
    ],
)

@app.callback(
    Output("tick", "interval"),
    Input("speed-ms", "value"),
)
def set_speed(v):
    try:
        v = int(v)
        return max(20, v)
    except Exception:
        return 120

@app.callback(
    Output("selected-track", "data"),
    Output("idx-slider", "max"),
    Output("idx-slider", "value"),
    Output("tick", "disabled"),
    Input("btn-drone", "n_clicks"),
    Input("btn-ctrl", "n_clicks"),
    Input("btn-play", "n_clicks"),
    Input("btn-pause", "n_clicks"),
    Input("tick", "n_intervals"),
    Input("map", "click_lat_lng"),
    State("selected-track", "data"),
    State("idx-slider", "value"),
    State("tick", "disabled"),
    prevent_initial_call=True,
)
def unified_controller(n_drone, n_ctrl, n_play, n_pause, n_tick, click_latlng,
                       track, cur_idx, tick_disabled):
    ctx = callback_context
    if not ctx.triggered:
        return no_update, no_update, no_update, no_update

    trig = ctx.triggered[0]["prop_id"].split(".")[0]

    new_track = track
    new_idx = int(cur_idx or 0)
    new_disabled = tick_disabled

    def track_len(t):
        return len(drone_points) if t == "drone" else len(ctrl_points)

    def clamp_idx(i, t):
        mx = max(track_len(t), 1) - 1
        i = int(i) if i is not None else 0
        return max(0, min(i, mx))

    if trig == "btn-drone":
        new_track = "drone"
        new_idx = 0
        new_disabled = True
    elif trig == "btn-ctrl":
        new_track = "controller"
        new_idx = 0
        new_disabled = True
    elif trig == "btn-play":
        mx = max(track_len(track), 1) - 1
        if mx >= 0 and int(cur_idx or 0) >= mx:
            new_idx = 0
        new_disabled = False
    elif trig == "btn-pause":
        new_disabled = True
    elif trig == "tick":
        if tick_disabled:
            return no_update, no_update, no_update, no_update
        mx = max(track_len(track), 1) - 1
        if mx <= 0:
            return track, mx, 0, True
        nxt = int(cur_idx or 0) + 1
        if nxt > mx:
            return track, mx, mx, True
        new_idx = nxt
    elif trig == "map":
        if click_latlng:
            lat, lon = click_latlng
            pts = drone_points if track == "drone" else ctrl_points
            if pts:
                best_i = 0
                best_d = float("inf")
                for i, (p_lat, p_lon) in enumerate(pts):
                    d = (p_lat - lat) ** 2 + (p_lon - lon) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = i
                new_idx = best_i
        new_disabled = True

    mx = max(track_len(new_track), 1) - 1
    new_idx = clamp_idx(new_idx, new_track)

    return new_track, mx, new_idx, new_disabled

@app.callback(
    Output("drone-marker", "center"),
    Output("ctrl-marker", "center"),
    Output("drone-trail", "positions"),
    Output("ctrl-trail", "positions"),
    Output("info-panel", "children"),
    Output("base-info-panel", "children"),
    Input("idx-slider", "value"),
    State("selected-track", "data"),
)
def update_visuals(idx, track):
    base_panel = base_info_box(base_info)

    idx = int(idx or 0)

    if track == "drone":
        main_pts, main_meta, main_times, main_kind = drone_points, drone_meta, drone_times, "Drone"
    else:
        main_pts, main_meta, main_times, main_kind = ctrl_points, ctrl_meta, ctrl_times, "Controller"

    if not main_pts:
        return center, center, [], [], html.Div("No valid GPS points.", style={"color": "#777"}), base_panel

    idx = max(0, min(idx, len(main_pts) - 1))

    main_pos = main_pts[idx]
    main_time = main_times[idx] if idx < len(main_times) else None

    if track == "drone":
        other_pts, other_times = ctrl_points, ctrl_times
        drone_pos = main_pos
        if other_pts and other_times and main_time is not None:
            jdx = nearest_index_by_time(other_times, main_time)
            ctrl_pos = other_pts[jdx]
        else:
            ctrl_pos = ctrl_points[0] if ctrl_points else center

        drone_trail = drone_points[: idx + 1]
        if other_pts and other_times and main_time is not None:
            jdx = nearest_index_by_time(other_times, main_time)
            ctrl_trail = ctrl_points[: jdx + 1]
        else:
            ctrl_trail = ctrl_points[:1] if ctrl_points else []

        info = info_box(main_kind, idx, main_meta, main_times)

        return drone_pos, ctrl_pos, drone_trail, ctrl_trail, info, base_panel

    else:
        other_pts, other_times = drone_points, drone_times
        ctrl_pos = main_pos
        if other_pts and other_times and main_time is not None:
            jdx = nearest_index_by_time(other_times, main_time)
            drone_pos = other_pts[jdx]
        else:
            drone_pos = drone_points[0] if drone_points else center

        ctrl_trail = ctrl_points[: idx + 1]
        if other_pts and other_times and main_time is not None:
            jdx = nearest_index_by_time(other_times, main_time)
            drone_trail = drone_points[: jdx + 1]
        else:
            drone_trail = drone_points[:1] if drone_points else []

        info = info_box(main_kind, idx, main_meta, main_times)

        return drone_pos, ctrl_pos, drone_trail, ctrl_trail, info, base_panel

if __name__ == "__main__":
    app.run(debug=True)
