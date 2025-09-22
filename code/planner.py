# +
# -*- coding: utf-8 -*-
# -*- authors : Vincent Roduit, Mina Tang, Sophie Strebel, Florian Comte,
#                 Mathieu Lemoine -*-
# -*- date : 2025-05-28 -*-
# -*- python version : 3.10.4 -*-
# -*- Description: Function that runs the full routing alogrithm -*-
# -

import pandas as pd
from routing import load_tables, get_k_paths, print_paths


def create_visualizer_with_delay(
    query_informations: dict, lr_model, trips_df: pd.DataFrame
) -> None:
    """Create a visualizer for the routing algorithm with delay probability estimation.
    This function sets up an interactive widget interface for users to input parameters
    such as start and end stops, arrival time, maximum transfers, date,
    weather conditions,

    Args:
        query_informations (dict): Information about the query,
                                        including Spark session and namespace.
        lr_model (model): Trained logistic regression model for delay
                            probability estimation.
        trips_df (pd.DataFrame): DataFrame containing trip information
    """
    import datetime
    import time
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import ipywidgets as widgets
    from IPython.display import display
    from pyspark.sql import functions as F

    spark = query_informations.get("spark")

    # Loads tables and graph
    df_timetable, df_stops_to_stops, df_stops_info, df_transport_mode, G = load_tables(
        query_informations
    )
    trip_id_mappings = dict(
        df_timetable.groupby("trip_id").first()["ist_daten_trip_id"]
    )

    df_line_info = df_timetable.drop_duplicates(subset=['trip_id'])[['trip_id', 'route_short_name', 'trip_headsign']]

    # Widgets
    start_stop_name_dropdown = widgets.Dropdown(
        options=df_stops_info.sort_values(by="stop_name").stop_name.values,
        value=df_stops_info.sort_values(by="stop_name").stop_name.values[0],
        description="Start stop:",
        disabled=False,
        style={"description_width": "initial"},
    )

    end_stop_name_dropdown = widgets.Dropdown(
        options=df_stops_info.sort_values(by="stop_name").stop_name.values,
        value=df_stops_info.sort_values(by="stop_name").stop_name.values[1],
        description="End stop:",
        disabled=False,
        style={"description_width": "initial"},
    )

    start_time_input = widgets.TimePicker(
        description="Arrival time:", disabled=False, value=datetime.time(14, 30)
    )

    max_transfers = widgets.IntSlider(
        value=10, min=0, max=6, step=1, description="Max transfers:", disabled=False
    )

    selected_date = widgets.DatePicker(
        description="Arrival date:", disabled=False, value=datetime.date.today()
    )

    is_raining_checkbox = widgets.Checkbox(
        value=False, description="Raining?", disabled=False
    )

    is_temp_good_checkbox = widgets.Checkbox(
        value=False, description="Good temperature (> 15, < 25)?", disabled=False
    )

    compute_button = widgets.Button(
        description="Compute paths",
        disabled=False,
        tooltip="Click to compute the paths",
        icon="check",
    )

    output_plot = widgets.Output()

    path_selector = widgets.Dropdown(
        options=[], value=None, description="Select path:", disabled=False
    )

    new_trips_df = trips_df.select(
        "trip_id", "bpuic", "historical_avg_delay", "transport"
    ).dropDuplicates()
    average_historical_average_delay = new_trips_df.select(
        F.mean("historical_avg_delay").alias("avg_delay")
    ).collect()[0]["avg_delay"]

    def on_compute_button_clicked(b):
        with output_plot:
            output_plot.clear_output()
            print("Computing paths...")

            start_time = time.time()

            start_stop_id = df_stops_info[
                df_stops_info["stop_name"] == start_stop_name_dropdown.value
            ].index[0]
            end_stop_id = df_stops_info[
                df_stops_info["stop_name"] == end_stop_name_dropdown.value
            ].index[0]
            time_seconds = (
                start_time_input.value.hour * 3600 + start_time_input.value.minute * 60
            )
            max_transf_value = max_transfers.value
            weekday = str.lower(selected_date.value.strftime("%A"))
            is_raining = is_raining_checkbox.value
            is_temp_good = is_temp_good_checkbox.value

            # Compute the paths
            paths_found_df, trips_seq = get_k_paths(
                df_stops_info,
                df_transport_mode,
                G,
                source=start_stop_id,
                target=end_stop_id,
                desired_arrival_time=time_seconds,
                operating_day=weekday,
                max_transfers=max_transf_value,
            )
            if paths_found_df is None:
                print("No path found")
                return

            paths_found_df = paths_found_df.merge(df_line_info, how='left', on='trip_id')

            trips_seq["trip_id"] = trips_seq["trip_id"].apply(
                lambda trip_id: trip_id_mappings.get(trip_id, "")
            )

            elapsed_time = time.time() - start_time

            n_indices = len(set(paths_found_df["path_id"]))
            path_indices = list(range(n_indices))
            path_selector.options = path_indices
            path_selector.value = path_indices[0] if path_indices else None

            def update_figure(change):
                selected_index = path_selector.value
                selected_df = paths_found_df[
                    paths_found_df["path_id"] == selected_index
                ].sort_values(by="departure_time")
                selected_trip = trips_seq[trips_seq["path_id"] == selected_index]

                fig = px.scatter_mapbox(
                    selected_df,
                    lat="stop_lat",
                    lon="stop_lon",
                    color="travel_time",
                    color_continuous_scale=px.colors.sequential.Inferno,
                    zoom=12,
                    hover_name="stop_name",
                    title=f"Path {selected_index}",
                )

                fig.add_trace(
                    go.Scattermapbox(
                        lat=selected_df["stop_lat"],
                        lon=selected_df["stop_lon"],
                        mode="lines",
                        line=dict(width=3, color="red"),
                        name="Journey Path",
                    )
                )

                fig.update_layout(
                    mapbox_style="open-street-map",
                    margin={"r": 0, "t": 0, "l": 0, "b": 0},
                    showlegend=True,
                    coloraxis_colorbar=dict(title="Time travel (seconds)"),
                    autosize=True,
                    height=600,
                    width=1000,
                )

                fig.update_traces(marker=dict(size=9), selector=dict(mode="markers"))

                output_plot.clear_output()
                with output_plot:
                    display(fig)

                    arrival_datetime = datetime.datetime.combine(
                        selected_date.value, start_time_input.value
                    )

                    # Delay probability computation
                    def compute_delay_probabilities(
                        selected_trip,
                        desired_arrival_time,
                        day_of_week,
                        is_raining,
                        is_temp_good,
                    ):
                        import math

                        day = day_of_week.lower()
                        day_num = [
                            "monday",
                            "tuesday",
                            "wednesday",
                            "thursday",
                            "friday",
                            "saturday",
                            "sunday",
                        ].index(day) + 1
                        month = desired_arrival_time.month
                        arrival_hour = desired_arrival_time.hour

                        hour_sin = math.sin(2 * math.pi * arrival_hour / 24)
                        hour_cos = math.cos(2 * math.pi * arrival_hour / 24)

                        probabilities = []

                        for idx, row in selected_trip.iterrows():
                            trip_id_value = row["trip_id"]
                            stop_id_value = row["target"]

                            delay_temp = (
                                new_trips_df.filter(
                                    (F.col("trip_id") == trip_id_value)
                                    & (F.col("bpuic") == stop_id_value)
                                )
                                .select("historical_avg_delay")
                                .collect()
                            )

                            transport_temp = (
                                new_trips_df.filter(
                                    (F.col("trip_id") == trip_id_value)
                                    & (F.col("bpuic") == stop_id_value)
                                )
                                .select("transport")
                                .collect()
                            )

                            delay = (
                                delay_temp[0]["historical_avg_delay"]
                                if delay_temp
                                else average_historical_average_delay
                            )

                            transport = (
                                transport_temp[0]["transport"]
                                if transport_temp
                                else "walk"
                            )

                            input_model = pd.DataFrame(
                                [
                                    {
                                        "hour_sin": hour_sin,
                                        "hour_cos": hour_cos,
                                        "weekday": day_num,
                                        "month": month,
                                        "is_raining": int(is_raining),
                                        "is_good_temp": int(is_temp_good),
                                        "historical_avg_delay": delay,
                                        "transport": transport,
                                    }
                                ]
                            )

                            prediction = lr_model.transform(
                                spark.createDataFrame(input_model)
                            )
                            probabilities.append(
                                prediction.select("probability").collect()[0][
                                    "probability"
                                ][1]
                            )

                        proba_no_late = 1
                        for p_late in probabilities:
                            proba_no_late *= 1 - p_late

                        return proba_no_late

                    delay_probability = compute_delay_probabilities(
                        selected_trip,
                        desired_arrival_time=arrival_datetime,
                        day_of_week=weekday,
                        is_raining=is_raining,
                        is_temp_good=is_temp_good,
                    )

                    print(
                        f"\nEstimated probability of not having delay on any trip on the selected path: {delay_probability:.2%}\n"
                    )
                    print_paths(paths_found_df)

            path_selector.observe(update_figure, names="value")
            update_figure({"new": path_selector.value})
            print(f"Computation complete! Time taken: {elapsed_time:.2f} seconds")

    compute_button.on_click(on_compute_button_clicked)

    display(
        widgets.VBox(
            [
                start_stop_name_dropdown,
                end_stop_name_dropdown,
                start_time_input,
                max_transfers,
                selected_date,
                is_raining_checkbox,
                is_temp_good_checkbox,
                compute_button,
                path_selector,
                output_plot,
            ]
        )
    )
