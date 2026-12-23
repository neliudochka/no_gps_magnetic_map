import pandas as pd

from draw import plot_heatmap
from mdd_processing.preprocessing.magnetic_field import add_tfa
from mdd_processing.preprocessing.main import get_data_with_config, DATA_FINAL_CONFIG_PATH

file = "/home/mila/work/sem_december/20261203_101819_MD-R3_#0254_RF_rolling_med2325_ctf0.asc"
data = get_data_with_config(
        file, DATA_FINAL_CONFIG_PATH
    )

print(data.df)

add_tfa(data, data.column_names.total_field_anomaly_col,
        "rolling_med", 2325, 0)

print(data.df)
plot_heatmap(data.df, value_col="Total field anomaly [nT]", show_points=True)
