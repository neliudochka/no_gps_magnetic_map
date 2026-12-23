import logging
import math
import pathlib
import sys
from contextlib import contextmanager
import time
from enum import Enum
import pandas as pd
from pygments.unistring import xid_start

from draw import plot_heatmap
from .Data.Data import Data, get_line_ids
from .Data.DataConfig import DataConfig
from .external_gnss import merge_gnss_into_data, prepare_ext_gnss_data, rename_columns_eg, replace_own_col_with_eg
from .handle_date_time import add_utc_timestamps, add_date
from .interpolation import interpolate_for_lines
from .magnetic_calibration import apply_magnetometer_calibration
from .magnetic_field import add_total_field, add_tfa
from .sensors_offset import add_sensor_positions_by_heading
from .trajectory_segmentation import extract_tracks
from .attitude_determination import calculate_yaw, get_facing_tracks, calculate_tilted_yaw, get_yaw_of_track, \
    get_B_reference

INTERNAL_BASE_DIR = pathlib.Path(__file__).resolve().parent

# Fallback to package root '
_data_configs_dir = INTERNAL_BASE_DIR / "Data" / "data_configs"
if not _data_configs_dir.exists():
    import mdd_processing
    _pkg_root = pathlib.Path(mdd_processing.__file__).resolve().parent
    INTERNAL_BASE_DIR = _pkg_root / "preprocessing" 
    _data_configs_dir = INTERNAL_BASE_DIR / "Data" / "data_configs"

DATA_OWN_CONFIG_PATH = INTERNAL_BASE_DIR / "Data" / "data_configs" / "own.yaml"
DATA_FINAL_CONFIG_PATH = INTERNAL_BASE_DIR / "Data" / "data_configs" / "final.yaml"
DATA_EXTERNAL_GNSS_PATH = INTERNAL_BASE_DIR / "Data" / "data_configs" / "external_gnss.yaml"


class Step(Enum):
    def __new__(cls, description):
        obj = object.__new__(cls)
        value = len(cls.__members__) # index
        obj._value_ = value
        obj.description = description
        return obj

    DOWNLOAD = "Downloading data"
    CALIBRATE = "Calibrating magnetometer sensors"
    UTC_TIMESTAMPS = "Adding date and UTC timestamps"
    ORIENTATION = "Orientation calculation"
    TRAJECTORY_SEGMENTATION = "Trajectory segmentation. Heading calculation"
    FACING = "Determining facing direction"
    SIDE_TRACKS = "Calculating the coordinates of side tracks"
    GNSS_INTERPOLATION = "Interpolating GNSS data"
    TOTAL_FIELD = "Calculating total field"
    TOTAL_FIELD_ANOMALY = "Calculating total field anomaly"
    SAVE = "Saving results"

    @classmethod
    def max_value(cls):
        return len(cls) - 1

    @contextmanager
    def run(self, logger, callback=None, kwargs=None):
        logger.info(f"Step {self.value}: {self.description}")
        if kwargs:
            logger.info(f"Arguments {kwargs}")
        if callback:
            callback(self)

        start = time.perf_counter()
        try:
            yield
        except Exception:
            logger.exception(f"Failed at step {self.name}")
            raise
        finally:
            logger.debug(
                f"{self.name} completed in {time.perf_counter() - start:.3f}s"
            )


def get_data_with_config(data_path, config_path, delimiter=None) -> Data:
    dc = DataConfig.from_yaml(config_path)
    if data_path:
        data = Data.from_file(data_path, dc, delimiter=delimiter)
        if data.df.empty:
            raise ValueError(f"File {data_path} is empty")
        return data
    return Data.from_empty(data_path, dc, delimiter=delimiter)


def step_download(state, *, data_filepath, delim):
    state.data_own = get_data_with_config(
        data_filepath, DATA_OWN_CONFIG_PATH, delimiter=delim
    )
    return state.data_own


def step_calibrate(state, *, systeminfo_filepath):
    apply_magnetometer_calibration(systeminfo_filepath, state.data_own)
    return state.data_own


def step_timestamps(state, *, datetime_specified):
    if datetime_specified is not None or not state.data_own.has_date():
        add_date(state.data_own, datetime_specified)
    add_utc_timestamps(state.data_own)
    return state.data_own


def step_external_gnss(state, *, external_gnss_filepath):
    external_data = get_data_with_config(
        external_gnss_filepath, DATA_EXTERNAL_GNSS_PATH
    )
    prepare_ext_gnss_data(external_data)
    rename_columns_eg(external_data)
    merged_df = merge_gnss_into_data(state.data_own, external_data, max_diff_ms=5)
    state.data_own.df = replace_own_col_with_eg(merged_df, state.data_own.column_names, external_data.column_names)
    return state.data_own


def step_trajectory_segmentation(state, max_angle_diff, min_segment_len):
    extract_tracks(state.data_own, max_angle_diff, min_segment_len)
    print(state.data_own.df[state.data_own.column_names.track_id_col])
    if not state.data_own.df[state.data_own.column_names.track_id_col].notna().any():
        raise ValueError("No tracks found")
    state.data_own.renumber_tracks()
    return state.data_own


def step_orientation(state, yaw_smooth_n):
    # # check if there is enough acc data
    data = state.data_own
    accX, accY, accZ = (
        data.df[col]
        .interpolate(method="linear", limit_direction="both")
        .rolling(5, center=True, min_periods=1).median()
        for col in data.column_names.acc_cols
    )
    data.df[data.column_names.acc_cols[0]] = accX
    data.df[data.column_names.acc_cols[1]] = accY
    data.df[data.column_names.acc_cols[2]] = accZ

    # accxna, accyna, acczna = accX.isna(), accY.isna(), accZ.isna()
    acs = state.data_own.column_names.acc_cols
    # dgp = state.data_own.df.groupby([state.data_own.column_names.track_id_col])
    # accx_c, accy_c, accz_c = dgp[acs[0]].count(), dgp[acs[1]].count(), dgp[acs[2]].count()
    # min_dp = 50 # for 10 meters

    orig = state.data_own.df
    clean_df = state.data_own.df.dropna(subset=acs, how='any')
    state.data_own.df = clean_df
    yaws_s1, roll_s1, pitch_s1 = calculate_tilted_yaw(state.data_own, 1)
    yaws_s2, roll_s2, pitch_s2 = calculate_tilted_yaw(state.data_own, 2)
    state.data_own.df = orig
    yaws_s1 = pd.Series(yaws_s1, index=clean_df.index).rolling(yaw_smooth_n, center=True, min_periods=1).median()
    yaws_s2 = pd.Series(yaws_s2, index=clean_df.index).rolling(yaw_smooth_n, center=True, min_periods=1).median()

    roll_s1 = pd.Series(roll_s1, index=clean_df.index)
    roll_s2 = pd.Series(roll_s2, index=clean_df.index)

    pitch_s1 = pd.Series(pitch_s1, index=clean_df.index)
    pitch_s2 = pd.Series(pitch_s2, index=clean_df.index)

    y1na = yaws_s1.isna()
    y2na = yaws_s2.isna()
    m = ""
    if y1na.any():
        m += f"{state.data_own.column_names.yaw_s1_col} has NaN entries: {yaws_s1.index[y1na]}\n"
    if y2na.any():
        m += f"{state.data_own.column_names.yaw_s2_col} has NaN entries: {yaws_s2.index[y2na]}"
    if len(m):
        raise ValueError(m)

    state.data_own.df.loc[yaws_s1.index, state.data_own.column_names.yaw_s1_col] = yaws_s1
    state.data_own.df.loc[yaws_s2.index, state.data_own.column_names.yaw_s2_col] = yaws_s2

    state.data_own.df.loc[yaws_s1.index, "roll_s1"] = roll_s1
    state.data_own.df.loc[yaws_s1.index, "roll_s2"] = roll_s2

    state.data_own.df.loc[yaws_s1.index, "pitch_s1"] = pitch_s1
    state.data_own.df.loc[yaws_s1.index, "pitch_s2"] = pitch_s2


    # no declination for this case. Heading is used only for tracks identification
    B_ref_angle = 0
    state.data_own.df[state.data_own.column_names.yaw_s1_col] = (state.data_own.df[state.data_own.column_names.yaw_s1_col]
                                                                 + B_ref_angle) % 360
    state.data_own.df[state.data_own.column_names.yaw_s2_col] = (state.data_own.df[state.data_own.column_names.yaw_s2_col]
                                                                 + B_ref_angle) % 360

    # # check results
    # yt_col = state.data_own.column_names.yaw_track_col
    # tid_col = state.data_own.column_names.track_id_col
    #
    # mask = (state.data_own.df
    #        .dropna(subset=[tid_col])
    #        .groupby(tid_col)[yt_col]
    #        .apply(lambda x: x.isna().any()))
    # tracks_no_yaw = mask[mask].index.to_list()
    # if tracks_no_yaw:
    #      raise ValueError(f"No yaw is found for tracks {tracks_no_yaw}")

    return state.data_own


def step_facing(state, start_x, x_step, end_x, start_y, y_step, end_y):
    state.data_own.df[state.data_own.column_names.track_facing_col] = 1
    state.data_own.df[state.data_own.column_names.lon_col] = None
    state.data_own.df[state.data_own.column_names.lat_col] = None

    for i in state.data_own.get_track_ids():
        line_mask = state.data_own.df[
            state.data_own.column_names.track_id_col
        ] == i

        i_track_df = state.data_own.df[line_mask]

        first_row = i_track_df.index[0]
        state.data_own.df.loc[first_row, state.data_own.column_names.lon_col] = start_x
        state.data_own.df.loc[first_row, state.data_own.column_names.lat_col] = start_y

        last_row = i_track_df.index[-1]

        if x_step is not None and x_step != 0:
            state.data_own.df.loc[last_row, state.data_own.column_names.lon_col] = start_x
            state.data_own.df.loc[last_row, state.data_own.column_names.lat_col] = end_y

            dx = 0
            dy = end_y - start_y

            start_x += x_step
            start_y, end_y = end_y, start_y

        elif y_step is not None and y_step != 0:
            state.data_own.df.loc[last_row, state.data_own.column_names.lon_col] = end_x
            state.data_own.df.loc[last_row, state.data_own.column_names.lat_col] = start_y

            dx = end_x - start_x
            dy = 0

            start_y += y_step
            start_x, end_x = end_x, start_x

        else:
            raise ValueError("Either x_step or y_step must be provided")

        heading_rad = math.atan2(dx, dy)
        heading_deg = math.degrees(heading_rad)
        heading_deg = (heading_deg + 360) % 360

        state.data_own.df.loc[
            line_mask, state.data_own.column_names.heading_col
        ] = heading_deg

    return state.data_own


def step_side_tracks(state, use_facing):
    state.data_final = get_data_with_config(None, DATA_FINAL_CONFIG_PATH)
    state.data_final = add_sensor_positions_by_heading(state.data_own, state.data_final.config)
    state.data_final.gen_line_id()

    state.data_own.df.to_csv("lines")
    return state.data_final


def step_gnss_interpolation(state):
    lat_col = state.data_final.column_names.lat_col
    lon_col = state.data_final.column_names.lon_col
    id_col = state.data_final.column_names.line_id_col

    for i in get_line_ids(state.data_final.df, id_col):
        track_mask = state.data_final.df[id_col] == i

        # 2. Беремо копію даних цього треку
        i_track_df = state.data_final.df[track_mask].copy()

        i_track_df[lat_col] = pd.to_numeric(i_track_df[lat_col], errors='coerce')
        i_track_df[lon_col] = pd.to_numeric(i_track_df[lon_col], errors='coerce')

        # 3. Інтерполюємо пропущені значення (лінійно за замовчуванням)
        i_track_df[lat_col] = i_track_df[lat_col].interpolate(method='linear')
        i_track_df[lon_col] = i_track_df[lon_col].interpolate(method='linear')

        # 4. Записуємо інтерпольовані дані назад в оригінальний датафрейм
        state.data_final.df.loc[track_mask, [lat_col, lon_col]] = i_track_df[[lat_col, lon_col]]
    return state.data_final


def step_total_field(state):
    add_total_field(state.data_final)
    return state.data_final


def step_total_field_anomaly(state, filter_type, filt_window, cutoff_freq):
    add_tfa(state.data_final, state.data_final.column_names.total_field_anomaly_col, filter_type, filt_window, cutoff_freq)
    return state.data_final


def step_save(state, result_filepath, data_filepath, external_gnss_filepath, filter_type, filt_window, cutoff_freq):
    plot_heatmap(state.data_final.df, value_col = "Total field anomaly [nT]")
    if result_filepath is None:
        result_filepath = str(data_filepath).split(".")[0] + f"_{filter_type}{filt_window}_ctf{cutoff_freq}"
        if external_gnss_filepath:
            result_filepath = str(result_filepath).split(".")[0] + "_eg"  #eg = external_gnss
        result_filepath += ".asc"
    state.data_final.save(new_filepath=result_filepath, new_delimiter='\t')


PIPELINE = [
    {
        "step":  Step.DOWNLOAD,
        "func": step_download,
        "kwargs": lambda ctx: {
            "data_filepath": ctx["data_filepath"],
            "delim": ctx["delim"],
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.CALIBRATE,
        "func": step_calibrate,
        "kwargs": lambda ctx: {
            "systeminfo_filepath": ctx["systeminfo_filepath"],
        },
        "condition": lambda ctx: ctx["systeminfo_filepath"] is not None,
    },
    {
        "step": Step.UTC_TIMESTAMPS,
        "func": step_timestamps,
        "kwargs": lambda ctx: {
            "datetime_specified": ctx["datetime_specified"],
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.ORIENTATION,
        "func": step_orientation,
        "kwargs": lambda ctx: {
            "yaw_smooth_n": ctx["yaw_smooth_n"],
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.TRAJECTORY_SEGMENTATION,
        "func": step_trajectory_segmentation,
        "kwargs": lambda ctx: {
            "max_angle_diff": ctx["tr_seg_max_angle_diff"],
            "min_segment_len": ctx["tr_seg_min_segment_len"]
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.FACING,
        "func": step_facing,
        "kwargs": lambda ctx: {
            "start_x": ctx["start_x"],
            "x_step": ctx["x_step"],
            "start_y": ctx["start_y"],
            "end_y": ctx["end_y"],
            "y_step": ctx["y_step"],
            "end_x": ctx["end_x"],
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.SIDE_TRACKS,
        "func": step_side_tracks,
        "kwargs": lambda ctx: {
            "use_facing": ctx["use_facing"]
        },
        "condition": lambda ctx: True,
    },
    {
        "step": Step.GNSS_INTERPOLATION,
        "func": step_gnss_interpolation,
        "kwargs": lambda ctx: {},
        "condition": lambda ctx: True
    },
    {
        "step": Step.TOTAL_FIELD,
        "func": step_total_field,
        "kwargs": lambda ctx: {},
        "condition": lambda ctx: True
    },
    {
        "step": Step.TOTAL_FIELD_ANOMALY,
        "func": step_total_field_anomaly,
        "kwargs": lambda ctx: {
            "filter_type": ctx["filter_type"],
            "filt_window" : ctx["filt_window"],
            "cutoff_freq" : ctx["cutoff_freq"]
        },
        "condition": lambda ctx: True
    },
    {
        "step": Step.SAVE,
        "func": step_save,
        "kwargs": lambda ctx: {
            "result_filepath": ctx["result_filepath"],
            "data_filepath": ctx["data_filepath"],
            "external_gnss_filepath": ctx["external_gnss_filepath"],
            "filter_type": ctx["filter_type"],
            "filt_window": ctx["filt_window"],
            "cutoff_freq": ctx["cutoff_freq"]
        },
        "condition": lambda ctx: True
    },
]


class PipelineState:
    def __init__(self):
        self.data_original = None
        self.data_own = None
        self.data_final = None


def run_pipeline(pipeline, state, context, logger, progress_callback):
    for entry in pipeline:
        if not entry["condition"](context):
            continue

        step = entry["step"]
        func = entry["func"]
        kwargs = entry["kwargs"](context)

        with step.run(logger, progress_callback, kwargs):
            res = func(state, **kwargs)
        if res:
            logger.debug(f"\n{res.df}\n")


def preprocess(
    data_filepath,
    delim,
    systeminfo_filepath,
    result_filepath,
    datetime_specified,
    external_gnss_filepath=None,
    track_max_angle=None,
    track_min_len=None,
    fc_max_deviation=None,
    use_facing=None,
    filter_type=None,
    window_m=None,
    cutoff_freq=None,
    progress_callback=None,

    start_x=None,
    x_step=None,
    end_x=None,
    start_y=None,
    y_step=None,
    end_y=None,
    yaw_smooth_n=None
):
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    logger = logging.getLogger(__name__)

    state = PipelineState()

    context = {
        "data_filepath": data_filepath,
        "result_filepath": result_filepath,
        "delim": delim,
        "systeminfo_filepath": systeminfo_filepath,
        "datetime_specified": datetime_specified,
        "external_gnss_filepath": external_gnss_filepath,
        "state": state,

        "tr_seg_max_angle_diff": 20 if track_max_angle is None else track_max_angle,
        "tr_seg_min_segment_len": 10 if track_min_len is None else track_min_len,
        "fc_max_deviation": 90 if fc_max_deviation is None else fc_max_deviation,
        "use_facing": True if use_facing is None else use_facing,
        "filter_type": "rolling_med" if filter_type is None else filter_type,
        "filt_window": 15 if window_m is None else window_m,
        "cutoff_freq": 5 if cutoff_freq is None else cutoff_freq,

        "start_x": None if start_x is None else start_x,
        "x_step": None if x_step is None else x_step,
        "end_x": None if end_x is None else end_x,
        "start_y": None if start_y is None else start_y,
        "y_step": None if y_step is None else y_step,
        "end_y": None if end_y is None else end_y,
        "yaw_smooth_n": 0 if yaw_smooth_n is None else yaw_smooth_n,
    }

    run_pipeline(
        PIPELINE,
        state,
        context,
        logger,
        progress_callback,
    )

