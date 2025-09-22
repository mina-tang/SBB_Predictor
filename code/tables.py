from contextlib import closing


def sql_fetch(queries: dict, conn, batch_size: int = 100):
    """Execute SQL queries and fetch results in batches.
    Args:
        queries (str or list): SQL query or list of queries to execute.
        conn: Database connection object.
        batch_size (int): Number of rows to fetch in each batch.
    Yields:
        Rows fetched from the database.
    """
    if isinstance(queries, str):
        queries = [queries]

    with closing(conn.cursor()) as cur:
        for query in queries:
            cur.execute(query)
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                for row in rows:
                    yield row


# +
def create_tables(locations: list, query_informations: dict) -> None:
    """Create necessary tables for the SBB data processing.
    Args:
        locations (list): List of location patterns to filter stops.
        query_informations (dict): Dictionary containing query information such as 
                                    namespace and connection.
    """
    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    list(
        sql_fetch(
            [
                f"""DROP SCHEMA IF EXISTS {namespace} CASCADE""", 
                f"""CREATE SCHEMA IF NOT EXISTS {namespace}""",
            ],
            conn,
        )
    )

    location_condition = (
        "AND (" + " OR ".join([f"g.name LIKE '{loc}'" for loc in locations]) + ")"
    )
    print("creating stops_region...")
    create_stops_region(location_condition, query_informations)
    print("creating walking connections...")
    create_stops_to_stops(query_informations)
    print("creating stop_times...")
    create_stop_times(query_informations)
    print("creating timetable...")
    create_timetable(query_informations)
    print("Done !")


def create_stops_region(location_condition: list, query_informations: dict) -> None:
    """Create a table of stops within a specified region based on location conditions.
    Args:
        location_condition (list): List of location conditions to filter stops.
        query_informations (dict): Dictionary containing query information such as
                                    namespace and connection.
    """
    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    sharedNS = query_informations.get("sharedNS")

    _ = list(
        sql_fetch(
            [
                f"""DROP TABLE IF EXISTS {namespace}.sbb_stops_region""",
                f"""CREATE TABLE {namespace}.sbb_stops_region AS
        SELECT DISTINCT 
            s.stop_id, 
            s.stop_name, 
            s.stop_lat, 
            s.stop_lon
        FROM {sharedNS}.sbb_stops s
        LEFT JOIN {sharedNS}.geo g 
            ON ST_Contains(ST_GeomFromBinary(g.wkb_geometry), ST_Point(s.stop_lon, s.stop_lat))
        WHERE 
            s.pub_date = DATE '2024-07-01'
            {location_condition}
            AND s.stop_id NOT LIKE 'Parent%'
    """,
            ],
            conn,
        )
    )


def create_stops_to_stops(query_informations: dict) -> None:
    """Create a table of stops to stops with distances between them.
    Args:
        query_informations (dict): Dictionary containing query information such as
                                    namespace and connection.
    """

    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    sharedNS = query_informations.get("sharedNS")
    _ = list(
        sql_fetch(
            [
                f"""DROP TABLE IF EXISTS {namespace}.sbb_stops_to_stops_region""",
                f"""CREATE TABLE {namespace}.sbb_stops_to_stops_region AS
            SELECT 
                a.stop_id AS stop_id_a, 
                b.stop_id AS stop_id_b,
                ST_Distance(
                    to_spherical_geography(ST_Point(a.stop_lon, a.stop_lat)), 
                    to_spherical_geography(ST_Point(b.stop_lon, b.stop_lat))
                ) AS distance
            FROM {namespace}.sbb_stops_region a
            JOIN {namespace}.sbb_stops_region b
                ON a.stop_id <> b.stop_id -- Avoid self-joins
            WHERE 
                ST_Distance(
                    to_spherical_geography(ST_Point(a.stop_lon, a.stop_lat)), 
                    to_spherical_geography(ST_Point(b.stop_lon, b.stop_lat))
                ) <= 500
            """,
            ],
            conn,
        )
    )


def create_stop_times(query_informations: dict) -> None:
    """Create a table of stop times for stops in the specified region.
    Args:
        query_informations (dict): Dictionary containing query information such as
                                    namespace and connection.
    """

    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    sharedNS = query_informations.get("sharedNS")
    _ = list(
        sql_fetch(
            [
                f"""DROP TABLE IF EXISTS {namespace}.sbb_stop_times_region""",
                f"""CREATE TABLE {namespace}.sbb_stop_times_region AS
            SELECT 
                t.route_id,
                t.trip_headsign,
                r.route_short_name,
                st.trip_id,
                r.route_desc AS transport,
                st.stop_id,
                st.departure_time,
                st.arrival_time,
                st.stop_sequence,
                c.monday,
                c.tuesday,
                c.wednesday,
                c.thursday,
                c.friday,
                c.saturday,
                c.sunday,
                ss.stop_name,
                ss.stop_lat,
                ss.stop_lon
            FROM (
                SELECT * FROM {sharedNS}.sbb_stop_times 
                WHERE stop_id IN (SELECT stop_id FROM {namespace}.sbb_stops_region)
                  AND pub_date = DATE '2024-07-01'
            ) st
            JOIN {sharedNS}.sbb_trips t
                ON st.trip_id = t.trip_id
            JOIN {sharedNS}.sbb_routes r
                ON t.route_id = r.route_id
            JOIN {sharedNS}.sbb_calendar c
                ON t.service_id = c.service_id
            JOIN {namespace}.sbb_stops_region ss
                ON st.stop_id = ss.stop_id
            WHERE t.pub_date = DATE '2024-07-01'
              AND c.pub_date = DATE '2024-07-01'
              AND r.pub_date = DATE '2024-07-01'
              AND r.route_desc IS NOT NULL
            """,
            ],
            conn,
        )
    )


# -


def create_timetable(query_informations: dict) -> None:
    """Create a timetable table based on SBB istdaten for the year 2024.
    Args:
        query_informations (dict): Dictionary containing query information such as
                                    namespace and connection.
    """

    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    sharedNS = query_informations.get("sharedNS")
    _ = list(
        sql_fetch(
            [
                f"""DROP TABLE IF EXISTS {namespace}.df_timetable""",
                f"""CREATE TABLE {namespace}.df_timetable AS
            WITH istdaten_relevant_year AS (
                SELECT * FROM {sharedNS}.sbb_istdaten
                WHERE YEAR(operating_day) = 2024
            ),
            
            joined AS (
                SELECT
                    ist_daten.trip_id AS ist_daten_trip_id,
                    stops.*,
                    ROW_NUMBER() OVER (
                        PARTITION BY stops.trip_id, stops.stop_id, stops.departure_time, stops.arrival_time
                        ORDER BY ist_daten.dep_time
                    ) AS rn
                FROM
                    istdaten_relevant_year ist_daten
                JOIN
                    {namespace}.sbb_stop_times_region stops
                ON (
            (
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Monday' AND stops.monday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Tuesday' AND stops.tuesday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Wednesday' AND stops.wednesday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Thursday' AND stops.thursday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Friday' AND stops.friday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Saturday' AND stops.saturday = TRUE) OR
                (format_datetime(ist_daten.operating_day, 'EEEE') = 'Sunday' AND stops.sunday = TRUE)
            )
            AND CAST(ist_daten.bpuic AS VARCHAR) = CAST(stops.stop_id AS VARCHAR)
            AND format_datetime(ist_daten.dep_time, 'HH:mm:ss') = stops.departure_time
            AND format_datetime(ist_daten.arr_time, 'HH:mm:ss') = stops.arrival_time
                )
            )
            SELECT *
            FROM joined
            WHERE rn = 1""",
            ],
            conn,
        )
    )
