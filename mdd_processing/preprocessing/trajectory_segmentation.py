import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from scipy.stats import circmean, mode
from .Data.Data import Data


def compute_geodesic_heading(lat1, lon1, lat2, lon2):
    """Computes the geodesic azimuth (more accurate, WGS84 ellipsoid)."""
    g = Geodesic.WGS84.Inverse(lat1, lon1, lat2, lon2)
    return g['azi1'] % 360


def planar_heading(x1, y1, x2, y2):
    """Computes azimuth in degrees using projected (planar) coordinates."""
    return (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + 360) % 360


def heading_diff(h1, h2):
    """Returns the smallest angular difference between two headings."""
    return min(abs(h1 - h2), 360 - abs(h1 - h2))


def calculate_heading(df, start, end, lat_col='lat', lon_col='lon'):
    if end - start < 1:
        raise ValueError("End index must be greater than start index by at least 1.")
    h_ref = compute_geodesic_heading(df.iloc[start][lat_col], df.iloc[start][lon_col],
                            df.iloc[start+1][lat_col], df.iloc[start+1][lon_col])
    h_curr = compute_geodesic_heading(df.iloc[end][lat_col], df.iloc[end][lon_col],
                             df.iloc[end+1][lat_col], df.iloc[end+1][lon_col])
    return h_ref, h_curr


def segment_by_heading_incremental(df, lat_col, lon_col, yaw_col, max_angle_diff=50, min_segment_len=10):
    """
    Performs trajectory segmentation using an incremental greedy approach.
    Extends the segment one point at a time until the heading constraint is violated.
    """
    n = len(df)

    track_ids = np.full(n, np.nan)
    headings = np.full(n, np.nan)

    i = 0
    track = 1   #start count tracks from 1
    while i < n-1:
        j = i + 1
        while j < n-1:
            h_ref, h_curr = df[yaw_col].iloc[i], df[yaw_col].iloc[j]
            if i == j - 1:
                headings[i] = h_ref
            headings[j] = h_curr
            hd = heading_diff(h_ref, h_curr)

            if hd > max_angle_diff:
                break

            j += 1
        if len(track_ids[i:j]) >= min_segment_len:
            track_ids[i:j] = track
            track += 1
        i = j
    return track_ids, headings


def check_len_segment(lat1, lon1, lat2, lon2, min_len):
    geo = Geodesic.WGS84.Inverse(lat1, lon1, lat2, lon2)
    dist = geo['s12'] # in meters
    if dist >= min_len:
        return True
    return False


def calc_mean_angle(heading):
    angles = np.deg2rad(heading)
    cm = circmean(angles)
    return np.rad2deg(cm)


def normalize_angle_to180(angle):
    return np.mod(angle, 180)


def get_tracks_to_keep(data: Data, max_dev = 5):
    track_headings_to_keep = {}
    track_heading = get_angle_of_track(data, data.column_names.heading_col)

    track_headings_180 = normalize_angle_to180(np.array(list(track_heading.values()))).astype(int)

    heading_mode = mode(track_headings_180, axis=None).mode

    for track_id in track_heading.keys():
        if heading_diff(heading_mode, track_headings_180[track_id - 1]) <= max_dev:
            track_headings_to_keep[track_id] = track_heading[track_id]
    return track_headings_to_keep


def get_angle_of_track(data: Data, angle_col: str):
    track_angle = {}
    for track_id in range(1, data.num_tracks() + 1):
        m = (data.df[data.df[data.column_names.track_id_col] == track_id][angle_col]).dropna()
        track_angle[track_id] = calc_mean_angle(m)
    return track_angle

def heading_based_removal(data: Data, max_dev = 10):
    tracks_to_keep = get_tracks_to_keep(data, max_dev)
    data.df = data.df[
        data.df[data.column_names.track_id_col].isin(tracks_to_keep.keys())
    ]
    data.df[data.column_names.heading_track_col] = data.df[data.column_names.track_id_col].map(tracks_to_keep)
    data.renumber_tracks()
    data.df = data.df.reset_index(drop=True)


def extract_tracks(data: Data, max_angle_diff=30, min_segment_len=10):
    # df with indexes left
    clean_df = data.df.dropna(subset=[data.column_names.lat_col, data.column_names.lon_col, data.column_names.yaw_s1_col])
    track_ids, headings = segment_by_heading_incremental(clean_df,
                                                         data.column_names.lat_col,
                                                         data.column_names.lon_col,
                                                         data.column_names.yaw_s1_col,
                                                         max_angle_diff,
                                                         min_segment_len)

    track_ids = pd.Series(track_ids, index=clean_df.index)
    headings = pd.Series(headings, index=clean_df.index)
    data.df.loc[track_ids.index, data.column_names.track_id_col] = track_ids
    data.df.loc[headings.index, data.column_names.heading_col] = headings

    fill_nan_trackid_heading(data)
    data.df.to_csv("no_gps.csv")

    data.df = data.df.dropna(subset=[data.column_names.track_id_col]).reset_index(drop=True)# Варіант 1: Через фільтрацію за допомогою інверсії `~` та `.isin()` (найбільш «пандасний» та швидкий спосіб)

    # data.df = data.df[~data.df[data.column_names.track_id_col].isin([1, 5, 7, 10])].reset_index(drop=True)

    # heading_based_removal(data)


def fill_nan_trackid_heading(data: Data):
    track_col = data.column_names.track_id_col
    heading_col = data.column_names.heading_col
    for tr_id in data.df[track_col].dropna().unique():
        mask = data.df[track_col] == tr_id
        idx = data.df.index[mask]

        data.df.loc[idx[0]:idx[-1], track_col] = tr_id
        data.df.loc[idx[0]:idx[-1], heading_col] = data.df.loc[idx[0]:idx[-1], heading_col].ffill()


# def segment_by_heading_doubling(df, max_angle_diff=10, lat_col='lat', lon_col='lon'):
#     """
#     Performs trajectory segmentation using the double-and-search method.
#     Combines exponential search with binary search for efficient segment boundary detection.
#     """
#     n = len(df)
#     track_ids = np.zeros(n, dtype=int)
#     i = 0
#     track = 0
#     while i < n - 1:
#         a = 1
#         while i + a < n and test_heading_simple(df, i, i + a, max_angle_diff, lat_col, lon_col):
#             a *= 2
#         lo = i + a // 2
#         hi = min(i + a, n - 1)
#         while lo <= hi:
#             mid = (lo + hi) // 2
#             if test_heading_simple(df, i, mid, max_angle_diff, lat_col, lon_col):
#                 lo = mid + 1
#             else:
#                 hi = mid - 1
#         j = hi
#         track_ids[i:j + 1] = track
#         i = j + 1 #CHECK!!!!
#         track += 1
#     if i == n - 1:
#         track_ids[i] = track
#     df['track_id'] = track_ids
#     return df
