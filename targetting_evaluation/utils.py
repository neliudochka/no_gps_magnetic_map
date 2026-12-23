import math

import pandas as pd
from pathlib import Path
from geographiclib.geodesic import Geodesic
import numpy as np
from scipy.optimize import linear_sum_assignment
from datetime import datetime
from scipy.stats import circstd, circmean

from mdd_processing.preprocessing.main import get_data_with_config

CONFIG_PATH = "/media/mila/WinToUSB/Users/ropuh/mila/Code/project/mdd_processing/preprocessing/Data/data_configs/final.yaml"


def get_sc_gt(gt_path, scenario: int):
    """Get ground truth according to the scenario."""
    gt = pd.read_csv(Path(gt_path), index_col=False)

    gt["Longitude"] = gt["Longitude"].replace(",", ".", regex=True)
    gt["Latitude"] = gt["Latitude"].replace(",", ".", regex=True)
    gt["Latitude"] = gt["Latitude"].astype(float)
    gt["Longitude"] = gt["Longitude"].astype(float)

    return gt[gt["Scenario"] == scenario].reset_index(drop=True)


def is_date_prefix(name):
    prefix = name.split("_")[0]
    try:
        datetime.strptime(prefix, "%Y%m%d")
        return True
    except ValueError:
        return False


def get_eval(eval_dir, mt_postfix):
    missions = {}

    for m in eval_dir.iterdir():
        if not m.is_dir():
            continue

        sc_m = m.name
        subdirs = [p for p in m.iterdir() if p.is_dir()]
        dir_date = next((p for p in subdirs), None)

        mag_targets = pd.DataFrame(columns=["Latitude", "Longitude"])
        asc = None

        if dir_date:
            # target related stuff
            output_dir = next((p for p in dir_date.iterdir() if p.is_dir() and p.name == "outputs"), None)

            file = None
            if output_dir:
                # target's file
                file = next((f for f in output_dir.iterdir() if f.is_file() and f.name.endswith(mt_postfix)), None)

                # get processed asc
                asc_path = next((f for f in output_dir.iterdir() if f.is_file() and f.name.endswith(".asc")), None)

                if file:
                    mag_targets = pd.read_csv(file)
                    mag_targets["Latitude"] = mag_targets["Latitude"].astype(float)
                    mag_targets["Longitude"] = mag_targets["Longitude"].astype(float)

                if asc_path:
                    asc = get_data_with_config(asc_path, CONFIG_PATH)

        missions[sc_m] = (mag_targets, asc)

    return missions


def match_closest_points(A, B, max_dist, lat='Latitude', lon='Longitude'):
    expected_cols = ["index1", "index2", "dist", "azi"]

    n = len(A) if A is not None else 0
    m = len(B) if B is not None else 0

    if n == 0 or m == 0:
        return pd.DataFrame(columns=expected_cols)

    cost = np.zeros((n, m))

    for i, a in enumerate(A.itertuples()):
        for j, b in enumerate(B.itertuples()):

            g = Geodesic.WGS84.Inverse(
                getattr(a, lat), getattr(a, lon),
                getattr(b, lat), getattr(b, lon)
            )

            dist = g['s12']

            if dist <= max_dist:
                cost[i, j] = dist
            else:
                cost[i, j] = 1e9

    row_ind, col_ind = linear_sum_assignment(cost)
    rows = []

    for i, j in zip(row_ind, col_ind):
        dist = cost[i, j]

        if dist <= max_dist:
            g = Geodesic.WGS84.Inverse(
                A.iloc[i][lat], A.iloc[i][lon],
                B.iloc[j][lat], B.iloc[j][lon]
            )

            rows.append({
                "index1": A.iloc[i].name,
                "index2": B.iloc[j].name,
                "dist": dist,
                "azi": (g['azi1'] + 360) % 360
            })

    expected_cols = ["index1", "index2", "dist", "azi"]

    result = pd.DataFrame(rows)

    return result.reindex(columns=expected_cols)


def match_point_scene(eval_t, gt_t, max_dist=4):
    vec_m = {}
    m_valid = {}

    for name, m in eval_t.items():
        clp_m = match_closest_points(gt_t, m[0], max_dist)
        vec_m[name] = clp_m

        mt_new = None
        if (not m[0].empty) and (not clp_m.empty):
            mt_new = m[0].copy().loc[m[0].index.intersection(clp_m["index2"])]

        m_valid[name] = (mt_new, m[1])

    mag_df = (
        pd.concat(
            [df.assign(Mission=name) for name, df in vec_m.items()],
            ignore_index=True
        )
        .loc[:, ["Mission", "index1", "index2", "dist", "azi"]]
    )

    return m_valid, mag_df


def compute_stats(df, col):
    return {
        "count": len(df),
        "mean": df[col].mean(),
        "median": df[col].median(),
        "std": df[col].std(),
        "min": df[col].min(),
        "max": df[col].max(),
        "iqr": df[col].quantile(0.75) - df[col].quantile(0.25),
    }


def compute_circular_stats(df, col="azi"):
    angles = np.deg2rad(df[col].dropna())

    mean_angle = circmean(angles, high=2 * np.pi, low=0)
    std_angle = circstd(angles, high=2 * np.pi, low=0)

    return {
        # "circ_count": len(angles), #doubles count
        "circ_mean": np.rad2deg(mean_angle) % 360,
        "circ_std": np.rad2deg(std_angle)
    }


def bearing(p1, p2):
    lat1, lon1 = map(math.radians, p1)
    lat2, lon2 = map(math.radians, p2)

    dlon = lon2 - lon1

    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)

    angle = math.degrees(math.atan2(x, y))
    return (angle + 360) % 360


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

def get_frame_azimuth(sc):
    rows = []

    for mission_name, (_, asc) in sc.items():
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


def analyze_missions(df, dist_col="dist", azi_col="azi", title_prefix=""):
    missions = {}

    groups = list(df.groupby("Mission"))
    for (mission_name, g) in groups:
        stats = compute_stats(g, dist_col) | compute_circular_stats(g, azi_col)
        missions[f"{title_prefix}_{mission_name}"] = stats

    missions[title_prefix] = compute_stats(df, dist_col) | compute_circular_stats(df, azi_col)
    return pd.DataFrame.from_dict(missions)


def write_to_excel(output_dir_path, file_name, df):
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Alignment

    # Write DataFrame
    output_file = Path(f"{output_dir_path}/{file_name}.xlsx")
    df.to_excel(output_file)

    # Load workbook
    wb = load_workbook(output_file)
    ws = wb.active

    # Green fill for last column
    green_fill = PatternFill(
        fill_type="solid",
        start_color="90EE90",
        end_color="90EE90"
    )

    last_col = ws.max_column

    # Apply formatting to all cells
    for row in ws.iter_rows():
        for cell in row:
            # Wrap text
            cell.alignment = Alignment(
                wrap_text=True,
                vertical="center"
            )

    # Highlight last column
    for row in ws.iter_rows(min_col=last_col, max_col=last_col):
        for cell in row:
            cell.fill = green_fill

    # Auto-adjust column widths
    for column in ws.columns:
        max_length = 0
        column_letter = column[0].column_letter

        for cell in column:
            try:
                max_length = max(max_length, len(str(cell.value)))
            except Exception:
                pass

        # Add some padding
        adjusted_width = min(max_length + 4, 50)
        ws.column_dimensions[column_letter].width = adjusted_width

    # Auto-adjust row heights for wrapped text
    for row in ws.iter_rows():
        max_lines = 1

        for cell in row:
            if cell.value is not None:
                lines = str(cell.value).count("\n") + 1
                max_lines = max(max_lines, lines)

        ws.row_dimensions[cell.row].height = max(20, max_lines * 15)

    wb.save(output_file)


def trans_azi_to_rel_frame(d_abs, fr_azi):
    d = d_abs.copy()

    # build Mission → frame_azi lookup
    fr_map = dict(zip(fr_azi["Mission"], fr_azi["frame_azi"]))

    # add frame_azi column
    d["frame_azi"] = d["Mission"].map(fr_map)

    # compute relative azimuth
    d["azi_rel"] = (d["azi"] - d["frame_azi"]) % 360

    return d


def eval_scenario_targeting_res(to_eval_path, gt_path, sc, output_dir_path, targets_fn_postfix="targets.csv"):
    # get names for csv with the results
    gt_name = Path(gt_path).name.split(".")[0]
    to_eval_name = Path(to_eval_path).name

    # get gt and to_eval data
    gt = get_sc_gt(gt_path, sc)
    to_eval = get_eval(Path(to_eval_path), targets_fn_postfix)

    _, to_eval_df = match_point_scene(to_eval, gt, max_dist=4)
    to_eval_df = trans_azi_to_rel_frame(to_eval_df, get_frame_azimuth(to_eval))
    st = analyze_missions(to_eval_df, dist_col="dist", azi_col="azi_rel", title_prefix=to_eval_name)

    write_to_excel(output_dir_path, f"{gt_name}_{to_eval_name}", st)