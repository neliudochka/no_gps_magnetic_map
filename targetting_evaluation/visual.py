# in order to work properly needs some changes
import matplotlib.colors as mcolors
import colorsys
import pandas as pd
from matplotlib import pyplot as plt
import folium
from IPython.display import HTML
import numpy as np
import math

from targetting_evaluation.utils import compute_stats
from targetting_evaluation.utils import compute_circular_stats


def to_hex(color):
    return mcolors.to_hex(color)


def ensure_float(df, lat='Latitude', lon='Longitude'):
    if df is None:
        return None
    df[lat] = pd.to_numeric(df[lat], errors='coerce')
    df[lon] = pd.to_numeric(df[lon], errors='coerce')
    return df


def get_df_for_rect(asc):
    if asc is None:
        return None
    df = asc.df
    line_col = asc.column_names.line_id_col
    face_col = asc.column_names.track_facing_col
    lat_col = asc.column_names.lat_col
    lon_col = asc.column_names.lon_col

    f = df.groupby(line_col)[[face_col, lat_col, lon_col]].first()
    l = df.groupby(line_col)[[face_col, lat_col, lon_col]].last()

    bearings = [
        bearing((f.iloc[i][lat_col], f.iloc[i][lon_col]),
                (l.iloc[i][lat_col], l.iloc[i][lon_col]))
        for i in range(len(f))
    ]

    f['bearings'] = bearings
    l['bearings'] = bearings

    f['order'] = 0
    l['order'] = 1

    df_n = pd.concat([f, l]).sort_index().sort_values([line_col, 'order'])
    df_n = df_n.rename(columns={lat_col: "Latitude", lon_col: "Longitude"})
    return df_n


def adjust_brightness(color, factor=1.0):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0, min(1, l * factor))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return mcolors.to_hex((r, g, b))


def bearing(p1, p2):
    lat1, lon1 = map(math.radians, p1)
    lat2, lon2 = map(math.radians, p2)

    dlon = lon2 - lon1

    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)

    angle = math.degrees(math.atan2(x, y))
    return (angle + 360) % 360


def add_end_arrow(map_obj, locations, color):
    start = locations[0]
    end = locations[1]

    folium.Marker(
        location=end,
        icon=folium.DivIcon(
            html=f"""
            <div style="
                font-size:18px;
                color:{color};
                transform: rotate({bearing(start, end) - 90}deg);
                line-height:1;
            ">
                ➤
            </div>
            """
        )
    ).add_to(map_obj)


def draw_rect(map_obj, rect_df, base_color="red", name="Lines"):
    base_color = to_hex(base_color)

    fg = folium.FeatureGroup(name=name)
    for line_id, group in rect_df.groupby("Line ID"):
        group = group.sort_values("order")

        track_facing = group["Track facing"].iloc[0]

        if track_facing == 1:
            color = adjust_brightness(base_color, 0.5)
        elif track_facing == -1:
            color = adjust_brightness(base_color, 1.4)
        else:
            color = base_color

        locations = group[["Latitude", "Longitude"]].values.tolist()

        line = folium.PolyLine(
            locations=locations,
            color=color,
            weight=2
        ).add_to(fg)

        add_end_arrow(fg, locations, color)

    fg.add_to(map_obj)


def add_lines_layer(map_obj, asc, color, name):
    if asc is None:
        return None

    rect_df = get_df_for_rect(asc)
    draw_rect(map_obj, rect_df, color, name)


def draw_missions_maps(missions, gt_df):
    lat, lon = 'Latitude', 'Longitude'

    blocks = []

    def add_layer(map_obj, df, color, name, label=None):
        if df is None:
            return
        fg = folium.FeatureGroup(name=name)
        for _, row in df.iterrows():
            val = row.get(label)

            folium.CircleMarker(
                location=[row[lat], row[lon]],
                radius=4,
                color=color,
                fill=True,
                tooltip=(
                    folium.Tooltip(str(val), sticky=True)
                    if label and pd.notna(val)
                    else None
                )
            ).add_to(fg)
        fg.add_to(map_obj)

    gt_df = ensure_float(gt_df)

    for mission, (mt, asc) in missions.items():
        mt = ensure_float(mt)

        combined = pd.concat([
            df[[lat, lon]] for df in [gt_df, mt] if df is not None
        ]).dropna()

        if combined.empty:
            continue

        center_lat = (combined[lat].min() + combined[lat].max()) / 2
        center_lon = (combined[lon].min() + combined[lon].max()) / 2

        m = folium.Map(location=[center_lat, center_lon], zoom_start=19, max_zoom=20)

        add_lines_layer(m, asc, 'red', 'Lines')
        add_layer(m, gt_df, 'red', 'Ground truth', 'Object')
        add_layer(m, mt, 'blue', 'Magnetic', 'TFA')

        folium.LayerControl().add_to(m)

        legend_html = """
        <div style="
        position: fixed;
        bottom: 50px;
        left: 50px;
        z-index: 9999;
        background-color: white;
        padding: 10px;
        border: 2px solid grey;
        ">
        <b>Legend</b><br>
        <span style="color:red;">●</span> Ground truth<br>
        <span style="color:blue;">●</span> Magnetic<br>
        <span style="color:green;">●</span> Visual<br>
        <span style>━</span> f=1 - darker<br>
        <span style>━</span> f=-1 - lighter
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        blocks.append(f"""
        <div style="width: 50%; text-align: center;">
            <h3>{mission}</h3>
            {m._repr_html_()}
        </div>
        """)

        m.save(f"{mission}_map.html")

    # for 2 maps per row
    rows = []
    for i in range(0, len(blocks), 2):
        row = f"""
        <div style="display: flex; gap: 10px;">
            {blocks[i]}
            {blocks[i + 1] if i + 1 < len(blocks) else ""}
        </div>
        """
        rows.append(row)

    return HTML("".join(rows))


def draw_all_missions_one_map(missions, gt_df):
    lat, lon = 'Latitude', 'Longitude'

    def add_layer(map_obj, df, color, name, label=None):
        if df is None:
            return

        fg = folium.FeatureGroup(name=name)

        for _, row in df.iterrows():
            val = row.get(label)

            folium.CircleMarker(
                location=[row[lat], row[lon]],
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                tooltip=str(val) if label and pd.notna(val) else None
            ).add_to(fg)

        fg.add_to(map_obj)

    # --- two-color scheme per mission ---
    color_pairs = [
        ('blue', 'lightblue'),
        ('green', 'lightgreen'),
        ('purple', 'violet'),
        ('orange', 'peachpuff'),
        ('darkred', 'lightcoral'),
        ('cadetblue', 'lightgray'),
        ('darkgreen', 'lime'),
        ('black', 'gray'),
    ]

    mission_colors = {}

    gt_df = ensure_float(gt_df)

    # --- collect coordinates for centering ---
    all_coords = [gt_df[[lat, lon]]]

    for mt, _ in missions.values():
        mt = ensure_float(mt)

        if mt is not None:
            all_coords.append(mt[[lat, lon]])

    combined = pd.concat(all_coords).dropna()

    center_lat = (combined[lat].min() + combined[lat].max()) / 2
    center_lon = (combined[lon].min() + combined[lon].max()) / 2

    m = folium.Map(location=[center_lat, center_lon], zoom_start=18, max_zoom=20)

    # --- GT ---
    add_layer(m, gt_df, 'red', 'Ground truth', 'Object')

    # --- missions ---
    for (mission, (_, asc)), (mag_color, _) in zip(missions.items(), color_pairs):

        if asc is not None:
            add_lines_layer(m, asc, mag_color, f'{mission} - Lines')

    for (mission, (mt, asc)), (mag_color, vis_color) in zip(missions.items(), color_pairs):

        mission_colors[mission] = (mag_color, vis_color)

        mt = ensure_float(mt)

        if mt is not None:
            add_layer(m, mt, mag_color, f'{mission} - Magnetic', 'TFA')

    folium.LayerControl(collapsed=False).add_to(m)

    # --- legend ---
    legend_items = ""
    for mission, (mag_c, vis_c) in mission_colors.items():
        legend_items += f"""
        <div style="margin-bottom:6px;">
            <b>{mission}</b><br>
            <span style="color:{mag_c};">●</span> Magnetic<br>
            <span style="color:{vis_c};">●</span> Visual
        </div>
        """

    legend_html = f"""
    <div style="
    position: fixed;
    bottom: 50px;
    left: 50px;
    z-index: 9999;
    background-color: white;
    padding: 10px;
    border: 2px solid grey;
    font-size: 12px;
    max-height: 300px;
    overflow-y: auto;
    ">
    <b>Mission Legend</b><br>
    {legend_items}
    <hr>
    <span style="color:red;">●</span> Ground truth
    </div>
    """

    m.get_root().html.add_child(folium.Element(legend_html))

    # --- 70% size wrapper ---
    return HTML(f"""
    <div style="width:70%; margin:auto;">
        {m._repr_html_()}
    </div>
    """)


def plot_histogram_with_stats(df, col, mission, title_prefix="", bins=30):
    stats = compute_stats(df, col)

    fig, ax = plt.subplots()

    ax.hist(df[col].dropna(), bins=bins)
    ax.set_title(f"{title_prefix} - {mission} ({col})")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")

    text = "\n".join([
        f"count: {stats['count']}",
        f"mean: {stats['mean']:.2f}",
        f"median: {stats['median']:.2f}",
        f"std: {stats['std']:.2f}",
        f"min: {stats['min']:.2f}",
        f"max: {stats['max']:.2f}",
    ])

    ax.text(
        0.95, 0.95, text,
        transform=ax.transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.show()


def analyze_missions_vis(df, col="dist", title_prefix="", bins=30):
    plot_histogram_with_stats(df, col, "ALL", title_prefix, bins)
    groups = list(df.groupby("Mission"))
    n = len(groups)

    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows), subplot_kw={"projection": "polar"} if "azi" in col else {})
    axes = np.atleast_1d(axes).ravel()

    for ax, (mission, g) in zip(axes, groups):
        stats = compute_stats(g, col)

        ax.hist(g[col].dropna(), bins=bins)
        ax.set_title(f"{title_prefix} - {mission}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")

        text = "\n".join([
            f"count: {stats['count']}",
            f"mean: {stats['mean']:.2f}",
            f"median: {stats['median']:.2f}",
            f"std: {stats['std']:.2f}",
            f"min: {stats['min']:.2f}",
            f"max: {stats['max']:.2f}",
        ])

        ax.text(
            0.95, 0.95, text,
            transform=ax.transAxes,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )

    # remove empty subplots if odd number
    for i in range(len(groups), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.savefig("yeah")


def plot_azimuth_polar_with_stats(df, mission, title_prefix="", azi_col="azi", bin_deg=10):
    angles = np.deg2rad(df[azi_col].dropna())

    bins = np.deg2rad(np.arange(0, 361, bin_deg))
    counts, bin_edges = np.histogram(angles, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    stats = compute_circular_stats(df, azi_col)

    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)

    ax.bar(bin_centers, counts, width=np.diff(bin_edges), align='center')

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    ax.set_title(f"{title_prefix} - {mission} (Azimuth)")

    text = "\n".join([
        f"mean: {stats['mean']:.2f}",
        f"std: {stats['circ_std']:.2f}",
        # f"median: {stats['median']:.2f}",
    ])

    ax.text(
        0.95, 0.95, text,
        transform=ax.transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.show()


def analyze_azimuth_missions(df, title_prefix="", azi_col="azi", bin_deg=10):
    plot_azimuth_polar_with_stats(df, "ALL", title_prefix, azi_col, bin_deg)

    groups = list(df.groupby("Mission"))
    n = len(groups)

    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows), subplot_kw={"projection": "polar"})
    axes = axes.flatten()

    bins = np.deg2rad(np.arange(0, 361, bin_deg))

    for i, (mission, g) in enumerate(groups):
        ax = axes[i]

        angles = np.deg2rad(g[azi_col].dropna())
        counts, bin_edges = np.histogram(angles, bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        ax.bar(bin_centers, counts, width=np.diff(bin_edges), align='center')

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        stats = compute_circular_stats(g, azi_col)

        ax.set_title(f"{title_prefix} - {mission}")

        text = "\n".join([
            f"mean: {stats['mean']:.2f}",
            f"std: {stats['circ_std']:.2f}",
        ])

        ax.text(
            0.95, 0.95, text,
            transform=ax.transAxes,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )

    plt.tight_layout()
    plt.show()


def get_frame_azimuth(sc):
    rows = []

    for mission_name, (_, _, asc) in sc.items():
        df = get_df_for_rect(asc)
        if df is None:
            rows.append({
                "Mission": mission_name,
                "frame_azi": 0
            })
            continue
        df["bearings"] = df["bearings"] % 180
        rows.append({
            "Mission": mission_name,
            "frame_azi": df["bearings"].median()
        })

    return pd.DataFrame(rows)


def trans_azi_to_rel_frame(d_abs, fr_azi):
    d = d_abs.copy()

    # build Mission → frame_azi lookup
    fr_map = dict(zip(fr_azi["Mission"], fr_azi["frame_azi"]))

    # add frame_azi column
    d["frame_azi"] = d["Mission"].map(fr_map)

    # compute relative azimuth
    d["azi_rel"] = (d["azi"] - d["frame_azi"]) % 360

    return d