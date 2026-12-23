import math

import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from narwhals import String
from pandas import DataFrame

from .Data.Data import Data
from .Data.DataConfig import DataConfig


DIST_CENTER_SENSOR = 0.5


def stack_mag_data(d: Data) -> DataFrame:
    time_col = d.column_names.timestamp_col
    sen_col = d.column_names.sensor_id_col or "Sensor_ID"
    track_id_col = d.column_names.track_id_col
    mag1_cols = d.column_names.mag_cols1
    mag2_cols = d.column_names.mag_cols2
    res_mag_cols = d.column_names.mag_cols1
    id_cols = [c for c in d.df.columns if c not in [*mag1_cols, *mag2_cols]]

    out = pd.concat([
        d.df[id_cols + list(mag1_cols)]
        .rename(columns={mag1_cols[0]: res_mag_cols[0], mag1_cols[1]: res_mag_cols[1], mag1_cols[2]: res_mag_cols[2]})
        .assign(**{sen_col: 1}),
        d.df[id_cols + list(mag2_cols)]
        .rename(columns={mag2_cols[0]: res_mag_cols[0], mag2_cols[1]: res_mag_cols[1], mag2_cols[2]: res_mag_cols[2]})
        .assign(**{sen_col: 2}),
    ], ignore_index=True)

    return out.sort_values([track_id_col, sen_col, time_col]).reset_index(drop=True)


def compute_sensor_angle(base_angle, sensor_id):
    # first sensor - on the left
    # second sensor - on the right
    sensor_id = int(sensor_id)
    if sensor_id == 1:
        return  (base_angle - 90) % 360
    if sensor_id == 2:
        return (base_angle + 90) % 360

    raise ValueError(f"Sensor ID is either 1 or 2, but got {sensor_id}")


def compute_sensor_angle_with_facing(base_angle, facing, sensor_id):
    angle = compute_sensor_angle(base_angle, sensor_id)
    if facing == 1:
        return angle
    elif facing == -1:
        return (angle + 180 ) % 360
    else:
        raise ValueError(f"Facing must be 1 or -1, got: {facing}")


def compute_sensor_position(angle, facing, lat, lon, sensor_id, use_facing=False):
    if use_facing:
        s_angle = compute_sensor_angle_with_facing(angle, facing, sensor_id)
    else:
        s_angle = compute_sensor_angle(angle, sensor_id)

    dx = DIST_CENTER_SENSOR * math.cos(math.radians(s_angle))
    dy = DIST_CENTER_SENSOR * math.sin(math.radians(s_angle))

    # Нові координати на площині
    new_x = lat + dx
    new_y = lon + dy

    s_pos = (new_x, new_y)

    return s_pos


def compute_sensor_positions(angles, facings, lats, lons, sensor_ids, use_facing=False):
    s_coords = []
    for i in range(len(angles)):
        if lats[i] is not None:
            x, y = compute_sensor_position(angles[i], facings[i], lats[i], lons[i], sensor_ids[i], use_facing)
        else:
            x, y = None, None

        s_coords.append([x, y])

    return s_coords


def update_mag_sensors_coordinates(data: Data, use_facing: bool, angle_col_name) -> None:
    lats = data.df[data.column_names.lat_col].to_numpy()
    lons = data.df[data.column_names.lon_col].to_numpy()
    angles = data.df[angle_col_name].to_numpy()
    sen_ids = data.df[data.column_names.sensor_id_col].to_numpy()
    facings = None

    if use_facing:
        facings = data.df[data.column_names.track_facing_col].to_numpy()

    s_coords = compute_sensor_positions(angles, facings, lats, lons, sen_ids, use_facing)
    s_coords_arr = np.array(s_coords)
    data.df[data.column_names.lat_col] = pd.Series(s_coords_arr[:, 0])
    data.df[data.column_names.lon_col] = pd.Series(s_coords_arr[:, 1])


def add_sensor_positions(data: Data, data_final_config: DataConfig, use_facing: bool, angle_col_name: String) -> Data:
    data.df = stack_mag_data(data)
    data.replace_config(data_final_config)
    update_mag_sensors_coordinates(data, use_facing, angle_col_name)
    return data


def add_sensor_positions_by_yaw(source_data: Data, data_final_config: DataConfig) -> Data:
    return add_sensor_positions(
        source_data,
        data_final_config,
        angle_col_name=source_data.column_names.yaw_s1_col,
        use_facing=False
    )


def add_sensor_positions_by_heading(source_data: Data, data_final_config: DataConfig) -> Data:
    return add_sensor_positions(
        source_data,
        data_final_config,
        angle_col_name=source_data.column_names.heading_col,
        use_facing=True)
