# +
# -*- coding: utf-8 -*-
# -*- authors : Vincent Roduit, Mina Tang, Sophie Strebel, Florian Comte,
#                 Mathieu Lemoine -*-
# -*- date : 2025-05-28 -*-
# -*- python version : 3.10.4 -*-
# -*- Description: Functions used for the routing algorithm -*-

import pandas as pd
import numpy as np

try:
    import networkx as nx
except ImportError:
    import subprocess
    import sys

    subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx"])
    import networkx as nx
import heapq
import itertools
import time
import datetime
import plotly.express as px
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display


# +
def time_to_seconds(t: str) -> int:
    """Convert time in HH:MM:SS format to seconds.
    Args:
        t (str): Time in HH:MM:SS format.
    Returns:
        int: Time in seconds.
    """
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def seconds_to_min(seconds: int) -> float:
    """Convert seconds to minutes.
    Args:
        seconds (int): Time in seconds.
    Returns:
        float: Time in minutes.
    """
    return seconds / 60


def clean_timetable(df_timetable: pd.DataFrame) -> pd.DataFrame:
    """Clean the timetable DataFrame by converting the times to seconds.
    Args:
        df_timetable (DataFrame): DataFrame containing the timetable data.
    Returns:
        DataFrame: Cleaned timetable DataFrame.
    """
    df_timetable.loc[:, "arrival_time"] = df_timetable["arrival_time"].apply(
        time_to_seconds
    )
    df_timetable.loc[:, "departure_time"] = df_timetable["departure_time"].apply(
        time_to_seconds
    )
    df_timetable.loc[:, "stop_id"] = df_timetable["stop_id"].astype(str)
    df_timetable.loc[:, "stop_sequence"] = df_timetable["stop_sequence"].astype(int)
    df_timetable.loc[:, "trip_id"] = df_timetable["trip_id"].astype(str)
    dummy_cols = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    df_timetable["operating_days"] = df_timetable[dummy_cols].apply(
        lambda row: [day for day, val in row.items() if val], axis=1
    )
    df_timetable.drop(columns=dummy_cols, inplace=True)

    trip_sequences = []

    for trip_id, trip_data in df_timetable.groupby("trip_id"):
        trip_data = trip_data.sort_values("stop_sequence")
        departure_time = trip_data.iloc[0]["departure_time"]
        stops_sequence = tuple(trip_data["stop_id"].tolist())  # make hashable
        operating_days = tuple(trip_data.iloc[0]["operating_days"])
        trip_sequences.append((trip_id, departure_time, stops_sequence, operating_days))

    df_trip_sequences = pd.DataFrame(
        trip_sequences,
        columns=["trip_id", "departure_time", "stops_sequence", "operating_days"],
    )

    # Drop duplicates but keep the first occurrence
    df_unique = df_trip_sequences.drop_duplicates(
        subset=["stops_sequence", "departure_time"], keep="first"
    )

    # Get the list of "correct" trip_ids
    unique_trip_ids = df_unique["trip_id"].tolist()

    df_timetable = df_timetable[df_timetable["trip_id"].isin(unique_trip_ids)]

    return df_timetable


def clean_stops(df_stops: pd.DataFrame) -> pd.DataFrame:
    """Clean the stops DataFrame by adding a time column converting the distance to the
    travel time in seconds (assuming 50 meters per minute)

    Args:
        df_stops (DataFrame): DataFrame containing the stops data.

    Returns:
        DataFrame: Cleaned stops DataFrame.
    """
    df_stops["time"] = df_stops["distance"] / 50 * 60  # time in seconds
    return df_stops


def construct_graph(
    df_timetable: pd.DataFrame, df_stops_to_stops: pd.DataFrame
) -> nx.MultiDiGraph:
    """Construct a directed graph from the timetable and stops data. A node is
        represented by its stop_id, and edges represent travel times between stops.

        Edge attributes include (for a trip):
            * weight: travel time in seconds
            * departure_time: departure time from the source stop
            * arrival_time: arrival time at the target stop
            * trip_id: ID of the trip
            * transfer: boolean indicating if the edge is a transfer edge

        Edge attributes for transfer edges:
            * weight: transfer time in seconds
            * transfer: boolean indicating if the edge is a transfer edge

    Args:
        * df_timetable (DataFrame): DataFrame containing the timetable data.
        * df_stops_to_stops (DataFrame): DataFrame containing the stops to stops data.

    Returns:
        * G (MultiDiGraph): Directed graph with edges representing travel times
                            between stops.
    """
    G = nx.MultiDiGraph()
    for trip_id, trip_data in df_timetable.groupby("trip_id"):
        trip_data = trip_data.sort_values("stop_sequence")
        for i in range(len(trip_data) - 1):
            source = trip_data.iloc[i]
            target = trip_data.iloc[i + 1]
            source_stop = source["stop_id"]
            target_stop = target["stop_id"]
            departure_time = source["departure_time"]
            arrival_time = target["arrival_time"]
            travel_time = arrival_time - departure_time

            # Add edge from source stop to target stop while avoiding self loops
            if source_stop != target_stop:
                G.add_edge(
                    source_stop,
                    target_stop,
                    weight=travel_time,
                    departure_time=departure_time,
                    arrival_time=arrival_time,
                    trip_id=trip_id,
                    operating_day=source["operating_days"],
                    transfer=False,
                )

    # Add nearby stops as additional edges
    for _, row in df_stops_to_stops.iterrows():
        stop_a = row["stop_id_a"]
        stop_b = row["stop_id_b"]
        transfer_time = row["time"]

        # Only add one direction because df_stops_to_stops already contains the symmetry
        # (a, b) and (b, a) for each stop pair
        G.add_edge(
            stop_a, stop_b, weight=transfer_time, transfer=True, trip_id="transfer"
        )

    return G


# -


def find_k_best_journeys_with_transfers(
    G: nx.MultiDiGraph,
    source: str,
    target: str,
    desired_arrival_time: int,
    operating_day: str,
    k: int = 3,
    max_transfers: int = 6,
    timeout: int = 30,
):
    """Find the k best journeys from source to target with transfers.
    Args:
        G (MultiDiGraph): Directed graph with edges representing travel times
                      between stops.
        source (str): Source stop_id.
        target (str): Target stop_id.
        desired_arrival_time (int): Desired arrival time in seconds.
        operating_day (str): Operating day of the week.
        k (int): Number of paths to return.
        max_transfers (int): Maximum number of transfers allowed.
        timeout (int): Timeout in seconds for the search.
    Returns:
        list: List of k best paths, where each path is a list of edges.
    """
    G = G.copy()
    start_time = time.time()

    queue = []
    counter = itertools.count()
    results = []
    seen_paths = set()

    visited = dict()  # (node, transfers) → best_departure_time

    # Add transfer edges to the queue
    for u, v, data in G.in_edges(target, data=True):
        if data.get("transfer"):
            transfer_arrival = desired_arrival_time - data["weight"] - 5 * 60
            new_trip_id = data["trip_id"] + f"_{v}_{u}"
            transfer_edge = {
                "weight": data["weight"],
                "trip_id": new_trip_id,
                "operating_day": operating_day,
                "transfer": True,
                "arrival_time": desired_arrival_time,
                "departure_time": transfer_arrival,
            }
            travel_time = data["weight"]
            path = [(u, v, transfer_edge)]
            heapq.heappush(
                queue,
                (
                    travel_time,
                    0,
                    -transfer_arrival,
                    next(counter),
                    transfer_arrival,
                    new_trip_id,
                    path,
                ),
            )

        # Add trip edges to the queue
        elif not data.get("transfer") and operating_day in data["operating_day"]:
            if (
                data["arrival_time"] <= desired_arrival_time
                and operating_day in data["operating_day"]
            ):
                path = [(u, v, data)]
                trip_id = data["trip_id"]
                travel_time = data["weight"]
                heapq.heappush(
                    queue,
                    (
                        travel_time,
                        0,  # transfer count
                        -data["departure_time"],
                        next(counter),
                        data["departure_time"],
                        trip_id,
                        path,
                    ),
                )

    # Start the search
    while queue and len(results) < k:
        if time.time() - start_time > timeout:
            print("Search stopped due to timeout.")
            break

        travel_time, transfers, _, _, earliest_departure, last_trip_id, path = (
            heapq.heappop(queue)
        )
        curr_node = path[0][0]

        state_key = (curr_node, transfers)
        if state_key in visited and earliest_departure >= visited[state_key]:
            continue
        visited[state_key] = earliest_departure

        # If target is reached, add to path and remove used edges
        if curr_node == source:
            signature = tuple(
                (u, v, d.get("trip_id", f"transfer_{u}_{v}")) for u, v, d in path
            )
            if signature not in seen_paths:
                seen_paths.add(signature)
                results.append(list(reversed(path)))

                # Collect trip_ids from the found path (exclude transfers)
                used_trip_ids = {
                    d["trip_id"] for _, _, d in path if not d.get("transfer", False)
                }

                # Remove all matching trip_id edges from the graph
                edges_to_remove = [
                    (u, v)
                    for u, v, d in G.edges(data=True)
                    if not d.get("transfer", False) and d["trip_id"] in used_trip_ids
                ]
                for u, v in edges_to_remove:
                    G.remove_edge(u, v)

                # Clean queue: exclude entries containing any edge with used_trip_id
                new_queue = []
                for item in queue:
                    path_edges = item[-1]
                    if all(
                        not (
                            d["trip_id"] in used_trip_ids
                            and not d.get("transfer", False)
                        )
                        for _, _, d in path_edges
                    ):
                        new_queue.append(item)
                queue = new_queue
                heapq.heapify(queue)
            continue

        # Look at incoming edges
        for u, v, data in G.in_edges(curr_node, data=True):

            # Trip edges
            if not data.get("transfer") and operating_day in data["operating_day"]:
                if data["arrival_time"] <= earliest_departure:
                    new_travel_time = travel_time + (
                        earliest_departure - data["departure_time"]
                    )
                    new_trip_id = data["trip_id"]
                    new_transfers = transfers + int(new_trip_id != last_trip_id)
                    if new_transfers > max_transfers:
                        continue
                    heapq.heappush(
                        queue,
                        (
                            new_travel_time,
                            new_transfers,
                            -data["departure_time"],
                            next(counter),
                            data["departure_time"],
                            new_trip_id,
                            [(u, v, data)] + path,
                        ),
                    )

            # Transfer edges
            if data.get("transfer"):
                transfer_arrival = earliest_departure - data["weight"] - 5 * 60
                new_transfers = transfers + 1
                new_travel_time = travel_time + data["weight"] + 5 * 60
                new_trip_id = data["trip_id"] + f"_{curr_node}_{u}"
                if new_transfers > max_transfers:
                    continue
                if (curr_node, new_trip_id) in seen_paths:
                    continue
                transfer_edge = {
                    "weight": data["weight"],
                    "trip_id": new_trip_id,
                    "operating_day": operating_day,
                    "transfer": True,
                    "arrival_time": earliest_departure,
                    "departure_time": transfer_arrival,
                }
                heapq.heappush(
                    queue,
                    (
                        new_travel_time,
                        new_transfers,
                        -transfer_arrival,
                        next(counter),
                        transfer_arrival,
                        last_trip_id,
                        [(u, v, transfer_edge)] + path,
                    ),
                )

    return results


# +
def create_info_table(total_paths: pd.DataFrame) -> pd.DataFrame:
    """Create a DataFrame with travel information from the paths found. This is mainly
        used for the map display.
    Args:
        total_paths (list): List of paths found by the routing algorithm.
    Returns:
        DataFrame: DataFrame containing travel information for each path.
    """
    # Build the full travel info DataFrame
    df_travel_info = pd.DataFrame()
    for idx, path in enumerate(total_paths):
        df_path = pd.DataFrame(
            [{"source": u, "target": v, **data} for u, v, data in path]
        )
        df_path["path_id"] = idx
        df_path["num_changes"] = df_path["trip_id"].nunique() - 1
        df_path["travel_time"] = df_path.sort_values(by="arrival_time")[
            "weight"
        ].cumsum()
        df_travel_info = pd.concat([df_travel_info, df_path], ignore_index=True)

    trip_sequences = (
        df_travel_info.groupby("path_id")["trip_id"]
        .apply(lambda x: tuple(x.dropna()))
        .reset_index(name="trip_sequence")
    )

    unique_trip_sequences = trip_sequences.drop_duplicates(subset="trip_sequence")

    df_travel_info = df_travel_info[
        df_travel_info["path_id"].isin(unique_trip_sequences["path_id"])
    ]

    df_travel_info.sort_values(
        by=["arrival_time", "path_id"], ascending=False, inplace=True
    )

    return df_travel_info


def create_nodes_table(
    df_travel_info: pd.DataFrame, df_stops_info: pd.DataFrame
) -> pd.DataFrame:
    """Create a DataFrame with nodes information from the travel information DataFrame.
        This is mainly used for the map display.
    Args:
        df_travel_info (DataFrame): DataFrame containing travel information for each path.
        df_stops_info (DataFrame): DataFrame containing stops information.
    Returns:
        DataFrame: DataFrame containing nodes information for each path.
    """
    df_nodes = []

    for path_id, group in df_travel_info.groupby("path_id"):
        group = group.sort_values("departure_time").reset_index(drop=True)

        # First stop
        first_row = group.iloc[0]
        df_nodes.append(
            {
                "path_id": path_id,
                "stop_id": first_row["source"],
                "departure_time": first_row["departure_time"],
                "arrival_time": np.nan,
                "num_changes": first_row["num_changes"],
                "travel_time": 0,
                "trip_id": first_row["trip_id"],
            }
        )

        # Intermediate stops (source of current leg = target of previous)
        for idx in range(1, len(group)):
            df_nodes.append(
                {
                    "path_id": path_id,
                    "stop_id": group.iloc[idx]["source"],
                    "departure_time": group.iloc[idx]["departure_time"],
                    "arrival_time": group.iloc[idx - 1]["arrival_time"],
                    "num_changes": group.iloc[idx]["num_changes"],
                    "travel_time": group.iloc[idx - 1]["travel_time"],
                    "trip_id": group.iloc[idx-1]["trip_id"],
                }
            )

        # Last stop
        last_row = group.iloc[-1]
        df_nodes.append(
            {
                "path_id": path_id,
                "stop_id": last_row["target"],
                "departure_time": np.nan,
                "arrival_time": last_row["arrival_time"],
                "num_changes": last_row["num_changes"],
                "travel_time": last_row["travel_time"],
                 "trip_id": last_row["trip_id"],
            }
        )

    df_nodes = pd.DataFrame(df_nodes)
    df_nodes = df_nodes.merge(df_stops_info, on="stop_id", how="left")

    return df_nodes


def create_trip_sequences_table(
    df_timetable: pd.DataFrame, df_transport_mode: pd.DataFrame
) -> pd.DataFrame:
    """Function that returns, for each paths, the information about the last stop
        in each trip for the delay algorithm.

    Args:
        df_timetable (pd.DataFrame): DataFrame containing the timetable data.
        df_transport_mode (pd.DataFrame): DataFrame containing the transport mode data.

    Returns:
        pd.DataFrame: DataFrame containing the trip sequences for each path.
    """
    df_trip_sequences = pd.DataFrame()

    for path_id, group in df_timetable.groupby("path_id"):
        group = group.sort_values("departure_time").reset_index(drop=True)
        trip_sequence = group.drop_duplicates(subset="trip_id", keep="last")[
            ["target", "trip_id", "path_id"]
        ]
        # trip_sequence.rename(columns={'stop_id': 'source'}, inplace=True)
        if df_trip_sequences.empty:
            df_trip_sequences = trip_sequence
        else:
            df_trip_sequences = pd.concat(
                [df_trip_sequences, trip_sequence], ignore_index=True
            )

    df_trip_sequences = df_trip_sequences.merge(df_transport_mode, how="left")

    return df_trip_sequences


# -


def print_paths(paths_found_df:pd.DataFrame) -> None:
    """Function to print the paths
    
    Args:
        paths_found_df (pd.DataFrame): The dataframe containing the paths
                                        founded
    """
    
    paths_found_df.sort_values(by=['path_id', 'departure_time'], inplace=True)
    
    
    # Step 2: Compute need_change by comparing trip_id with the next one
    paths_found_df['need_change'] = (
        paths_found_df.groupby('path_id')['trip_id']
        .transform(lambda x: x.shift(-1) != x)
    )
    
    # Step 3: Set last stop of each path to False
    last_indices = paths_found_df.groupby('path_id').tail(1).index
    paths_found_df.loc[last_indices, 'need_change'] = False
    
    # Step 4: Set first stop of each path to True
    first_indices = paths_found_df.groupby('path_id').head(1).index
    paths_found_df.loc[first_indices, 'need_change'] = True
    
    # Step 2: Compute need_change as before
    paths_found_df['need_change'] = (
        paths_found_df.groupby('path_id')['trip_id']
        .transform(lambda x: x.shift(-1) != x)
    )
    
    # Step 3: For the last row in each path_id group, force need_change = False
    last_indices = paths_found_df.groupby('path_id').tail(1).index
    paths_found_df.loc[last_indices, 'need_change'] = False
    paths_found_df['walk'] = paths_found_df['trip_id'].apply(lambda x: 'transfer' in x)
    
    # Step 4: Set first stop of each path to True
    first_indices = paths_found_df.groupby('path_id').head(1).index
    paths_found_df.loc[first_indices, 'need_change'] = True
    
    for path_idx, path_data in paths_found_df.groupby('path_id'):
        dep_time = path_data.iloc[0]['departure_time']
        dep_time = datetime.datetime.fromtimestamp(dep_time, tz=datetime.timezone.utc).strftime('%H:%M:%S')
        arr_time = path_data.iloc[-1]['arrival_time']
        arr_time = datetime.datetime.fromtimestamp(arr_time, tz=datetime.timezone.utc).strftime('%H:%M:%S')
        num_changes = path_data.iloc[0]['num_changes']
        print(f"Path {path_idx}: Departure time: {dep_time}, Arrival time: {arr_time}, Number of changes: {num_changes} \n")
        stop_names = path_data['stop_name'].values
        print('->'.join(str(x) for x in stop_names if isinstance(x, str)))
        print("Changes: \n")
        for idx, row in path_data.loc[path_data['need_change'] == True].iterrows():
            if row['walk'] == False:
                trip = str(paths_found_df.iloc[idx + 1]['route_short_name']) + ' to ' + str(paths_found_df.iloc[idx + 1]['trip_headsign'])
            else:
                trip = 'walk'
            print(f"{row['stop_name']} ({trip})")
        print("------------------------ \n")


def get_k_paths(
    df_stops_info: pd.DataFrame,
    df_transport_mode: pd.DataFrame,
    G: nx.MultiDiGraph,
    source: str,
    target: str,
    desired_arrival_time: int,
    operating_day: str,
    k: int = 10,
    max_transfers: int = 6,
):
    """Get the k best paths from source to target with transfers.

    Args:
        df_stops_info (DataFrame): DataFrame containing stops information.
        df_transport_mode (DataFrame): DataFrame containing transport mode information.
        G (MultiDiGraph): Directed graph with edges representing travel times
                          between stops.
        source (str): Source stop_id.
        target (str): Target stop_id.
        desired_arrival_time (int): Desired arrival time in seconds.
        operating_day (str): Operating day of the week.
        k (int): Number of paths to return.
        max_transfers (int): Maximum number of transfers allowed.
    Returns:
        tuple: A tuple containing:
            - df_nodes (DataFrame): DataFrame containing nodes information for each path.
            - df_trip_sequences (DataFrame): DataFrame containing trip sequences for
                                                each path.
    """
    paths = find_k_best_journeys_with_transfers(
        G,
        source=source,
        target=target,
        desired_arrival_time=desired_arrival_time,
        operating_day=operating_day,
        k=k,
        max_transfers=max_transfers,
    )
    if len(paths) > 0:
        df_travel_info = create_info_table(paths)
        df_nodes = create_nodes_table(df_travel_info, df_stops_info)
        df_trip_sequences = create_trip_sequences_table(df_travel_info, df_transport_mode)
    else:
        return None, None

    return df_nodes, df_trip_sequences


def load_tables(query_informations: dict) -> tuple:
    """Load the necessary tables from the database for the routing algorithm.
    Args:
        query_informations (dict): Dictionary containing the query information,
                                   including 'namespace' and 'conn'.
    Returns:
        tuple: A tuple containing:
            - df_timetable (DataFrame): DataFrame containing the timetable data.
            - df_stops_to_stops (DataFrame): DataFrame containing the stops to
                                                stops data.
            - df_stops_info (DataFrame): DataFrame containing stops information.
            - df_transport_mode (DataFrame): DataFrame containing transport
                                                mode information.
            - G (MultiDiGraph): Directed graph with edges representing travel times
                          between stops.
    """
    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    # Load data used in the next part
    print("Loading df_timetable...")
    df_timetable = pd.read_sql(f"SELECT * FROM {namespace}.df_timetable", conn)
    print("Loading df_stops_to_stops...")
    df_stops_to_stops = pd.read_sql(
        f"SELECT * FROM {namespace}.sbb_stops_to_stops_region", conn
    )
    print("Loading df_stops_info")
    df_stops_info = (
        df_timetable[["stop_id", "stop_name", "stop_lat", "stop_lon"]]
        .copy()
        .drop_duplicates()
    )
    df_stops_info.set_index("stop_id", inplace=True)

    print("Cleaning tables...")
    df_timetable = clean_timetable(df_timetable)
    df_stops_to_stops = clean_stops(df_stops_to_stops)

    df_transport_mode = df_timetable.drop_duplicates(subset="trip_id")[
        ["trip_id", "transport"]
    ]

    print("Constructing Graph...")
    G = construct_graph(df_timetable, df_stops_to_stops)

    return df_timetable, df_stops_to_stops, df_stops_info, df_transport_mode, G
