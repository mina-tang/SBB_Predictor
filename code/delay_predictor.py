# +
# -*- coding: utf-8 -*-
# -*- authors : Vincent Roduit, Mina Tang, Sophie Strebel, Florian Comte,
#                 Mathieu Lemoine -*-
# -*- date : 2025-05-28 -*-
# -*- python version : 3.10.4 -*-
# -*- Description: Define the delay predictor algorithm -*-

import math
from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.sql.functions import col, sin, cos, when
import pandas as pd
import numpy as np
from pyspark.sql.functions import col, dayofweek, sin, cos, hour, dayofyear
from pyspark.sql import SparkSession
from pyspark.ml.feature import (
    VectorAssembler,
    StringIndexer,
    OneHotEncoder,
    StandardScaler,
)
from pyspark.ml import Pipeline
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import (
    radians,
    sin,
    cos,
    sqrt,
    atan2,
    col,
    row_number,
    when,
    isnan,
)
from pyspark.sql.window import Window
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import (
    StringIndexer,
    VectorAssembler,
    StandardScaler,
    OneHotEncoder,
)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import col, when, lit, avg
from pyspark.ml import PipelineModel
from sklearn.metrics import ConfusionMatrixDisplay


def prepare_weather_data(query_informations: dict) -> "pyspark.sql.DataFrame":
    """
    Prepare the weather data by reading from HDFS, exploding the observations
    and filtering for valid years.

    Args:
        query_informations (dict): Contains Spark session and other necessary 
                                    information.
    Returns:
        pyspark.sql.DataFrame: Processed weather DataFrame with relevant columns.
    """
    WEATHER_HISTORY_HDFS_PATH = "/data/com-490/json/weather_history/"

    spark = query_informations.get("spark")

    exploded_weather_df = (
        spark.read.json(WEATHER_HISTORY_HDFS_PATH, multiLine=True)
        .withColumn("observation", F.explode("observations"))
        .drop("observations")
    )

    exploded_weather_df = exploded_weather_df.withColumn(
        "observation_time_tz",
        F.from_utc_timestamp(
            F.from_unixtime(F.col("observation.valid_time_gmt")), "Europe/Zurich"
        ),
    )

    exploded_weather_df = (
        exploded_weather_df.withColumn("year", F.year("observation_time_tz"))
        .withColumn("month", F.month("observation_time_tz"))
        .withColumn("dayofmonth", F.dayofmonth("observation_time_tz"))
        .withColumn("hour", F.hour("observation_time_tz"))
        .withColumn("minute", F.minute("observation_time_tz"))
    )

    exploded_weather_df = exploded_weather_df.select(
        "metadata",
        "site",
        "observation_time_tz",
        "year",
        "month",
        "dayofmonth",
        "hour",
        "minute",
        "observation",
    )

    aggregated_weather_df = exploded_weather_df.groupBy("year").agg(
        F.countDistinct("month").alias("month_count")
    )
    weather_valid_years = [
        row["year"]
        for row in aggregated_weather_df.filter(F.col("month_count") == 12)
        .select("year")
        .collect()
    ]

    weather_df = exploded_weather_df.filter(
        F.col("year").isin(weather_valid_years)
    ).select(
        "site",
        "observation_time_tz",
        F.col("observation.valid_time_gmt").alias("valid_time_gmt"),
        F.col("observation.clds").alias("clds"),
        F.col("observation.day_ind").alias("day_ind"),
        F.col("observation.dewPt").alias("dewPt"),
        F.col("observation.feels_like").alias("feels_like"),
        F.col("observation.gust").alias("gust"),
        F.col("observation.heat_index").alias("heat_index"),
        F.col("observation.obs_name").alias("obs_name"),
        F.col("observation.precip_hrly").alias("precip_hrly"),
        F.col("observation.precip_total").alias("precip_total"),
        F.col("observation.pressure").alias("pressure"),
        F.col("observation.rh").alias("rh"),
        F.col("observation.temp").alias("temp"),
        F.col("observation.uv_desc").alias("uv_desc"),
        F.col("observation.uv_index").alias("uv_index"),
        F.col("observation.vis").alias("vis"),
        F.col("observation.wc").alias("wc"),
        F.col("observation.wdir").alias("wdir"),
        F.col("observation.wdir_cardinal").alias("wdir_cardinal"),
        F.col("observation.wspd").alias("wspd"),
        F.col("observation.wx_phrase").alias("wx_phrase"),
        F.col("observation.snow_hrly").alias("snow_hrly"),
        "year",
        "month",
        "dayofmonth",
        "hour",
        "minute",
    )

    return (
        weather_df.withColumnRenamed("hour", "weather_hour")
        .withColumnRenamed("month", "weather_month")
        .withColumnRenamed("dayofmonth", "weather_day")
    )


def prepare_trips_data(query_informations: dict) -> "pyspark.sql.DataFrame":
    """Prepare the trips data by reading from the database, filtering for frequent 
    trips, and calculating various time-related features.

    Args:
        query_informations (dict): Contains Spark session and other
                                    necessary information.

    Returns:
        pyspark.sql.DataFrame: Processed trips DataFrame with relevant columns.
    """
    namespace = query_informations.get("namespace")
    conn = query_informations.get("conn")
    spark = query_informations.get("spark")

    choosen_region_df = pd.read_sql(
        f"""SELECT * FROM {namespace}.sbb_stops_region""", conn
    )
    choosen_region_spark_df = spark.createDataFrame(
        choosen_region_df,
        schema=StructType(
            [
                StructField("stop_id", StringType(), True),
                StructField("stop_name", StringType(), True),
                StructField("stop_lat", DoubleType(), True),
                StructField("stop_lon", DoubleType(), True),
            ]
        ),
    )

    choosen_region_spark_df.createOrReplaceTempView("sbb_stops_region")

    filtered_istdaten_df = spark.sql(
        f"""
        WITH frequent_trips_tl AS (
            SELECT trip_id
            FROM iceberg.sbb.istdaten
            WHERE YEAR(operating_day) = 2024
            GROUP BY trip_id
            HAVING COUNT(DISTINCT operating_day) >= 200
        ),
        
        istdaten_trip_ids AS (
            SELECT DISTINCT tl.trip_id
            FROM frequent_trips_tl tl
            LEFT JOIN iceberg.sbb.istdaten istdaten ON tl.trip_id = istdaten.trip_id
            WHERE istdaten.stop_name IN (SELECT DISTINCT stop_name FROM sbb_stops_region)
        )
        SELECT 
            ist.operating_day,
            ist.trip_id,
            ist.bpuic,
            ist.arr_time,
            ist.arr_actual,
            ist.dep_time,
            ist.dep_actual,
            ist.transport
        FROM iceberg.sbb.istdaten ist
        WHERE YEAR(ist.operating_day) = 2024 
            AND ist.trip_id IN (SELECT trip_id FROM istdaten_trip_ids)
            AND ist.failed = false 
            AND ist.unplanned = false
    """
    )

    trip_window = Window.partitionBy("operating_day", "trip_id").orderBy(
        F.col("arr_time").asc_nulls_first(), F.col("arr_actual").asc_nulls_first()
    )

    trip_sequences_df = (
        filtered_istdaten_df.withColumn("sequence", F.row_number().over(trip_window))
        .withColumn(
            "start_time", F.first("dep_time", ignorenulls=True).over(trip_window)
        )
        .withColumn("arr_time_rel", F.expr("arr_time - start_time"))
        .withColumn("arr_actual_rel", F.expr("arr_actual - start_time"))
        .withColumn("dep_time_rel", F.expr("dep_time - start_time"))
        .withColumn("dep_actual_rel", F.expr("dep_actual - start_time"))
    )

    trip_sequences_df.cache()

    trips_df = trip_sequences_df.withColumn(
        "delay_class",
        (
            (F.col("arr_actual_rel").cast("long") - F.col("arr_time_rel").cast("long"))
            >= 300
        ).cast("int"),
    )  # Note that we considered a delay in the departure here.

    trips_df = (
        trips_df.withColumn("hour", F.hour("start_time"))
        .withColumn("weekday", F.dayofweek("operating_day"))
        .withColumn("month", F.month("operating_day"))
    )
    # Calculate historical delay
    avg_delay_df = trips_df.groupBy("bpuic", "trip_id").agg(
        F.avg(
            F.col("arr_actual_rel").cast("long") - F.col("arr_time_rel").cast("long")
        ).alias("historical_avg_delay")
    )

    trips_df = trips_df.join(avg_delay_df, on=["bpuic", "trip_id"], how="left")

    return trips_df


def undersample(df):
    """Undersample the majority class in a DataFrame to balance the classes.
    Args:
        df (DataFrame): Input DataFrame with a 'delay_class' column.
    Returns:
        DataFrame: Resampled DataFrame with balanced classes.
    """
    major_df = df.filter(F.col("delay_class") == 0)
    minor_df = df.filter(F.col("delay_class") == 1)

    major_count = major_df.count()
    minor_count = minor_df.count()

    if major_count == 0:
        # Nothing to undersample, return the minor class only
        return minor_df
    if minor_count == 0:
        # No minority class to guide sampling, return the majority class
        return major_df

    frac = (minor_count * 5) / major_count
    frac = min(frac, 1.0)  # Cap the fraction at 1.0 to avoid oversampling

    major_df_sampled = major_df.sample(withReplacement=False, fraction=frac)

    return major_df_sampled.union(minor_df)


def resample_mixed(
    df: "pyspark.sql.DataFrame", target_major_ratio: float = 0.6, seed: int = None
) -> "pyspark.sql.DataFrame":

    # Separate majority and minority classes
    majority_df = df.filter(F.col("delay_class") == 0)
    minority_df = df.filter(F.col("delay_class") == 1)

    # Count current class sizes
    count_major = majority_df.count()
    count_minor = minority_df.count()

    # Determine how many samples to keep/create
    total_desired = count_minor / (1 - target_major_ratio)
    new_major_count = int(total_desired * target_major_ratio)
    new_minor_count = int(total_desired * (1 - target_major_ratio))

    # Undersample majority class
    majority_resampled = majority_df.sample(
        withReplacement=False,
        fraction=min(1.0, new_major_count / count_major),
        seed=seed,
    )

    # Oversample minority class
    oversample_ratio = new_minor_count / count_minor
    minority_resampled = minority_df.sample(
        withReplacement=True, fraction=oversample_ratio, seed=seed
    )

    # Combine and shuffle
    df_resampled = majority_resampled.union(minority_resampled)

    return df_resampled


def prepare_train_test_split(features_df: "pyspark.sql.DataFrame") -> tuple:
    """
    Prepare the train-test split for the features DataFrame, handling class imbalance
    by undersampling the majority class and optionally applying class weights.
    Args:
        features_df (pyspark.sql.DataFrame): DataFrame containing features and labels.
    Returns:
        tuple: (train DataFrame, test DataFrame)
    """
    # Train test split (standard 80/20 split)
    pre_sampling_train, test = features_df.randomSplit([0.8, 0.2], seed=42)

    train = undersample(pre_sampling_train)  # Or use resample_mixed(features_df)
    use_weights = False  # Can change this boolean to use weights also
    if use_weights:
        # Count the imbalance to weight it out
        num_delayed = pre_sampling_train.filter(F.col("delay_class") == 1).count()
        num_ontime = pre_sampling_train.filter(F.col("delay_class") == 0).count()
        total = num_delayed + num_ontime

        weight_for_1 = total / (2.0 * num_delayed)
        weight_for_0 = total / (2.0 * num_ontime)
    else:
        weight_for_1 = 1
        weight_for_0 = 1

    train = train.withColumn(
        "class_weight",
        F.when(F.col("delay_class") == 1, weight_for_1).otherwise(weight_for_0),
    )
    test = test.withColumn(
        "class_weight",
        F.when(F.col("delay_class") == 1, weight_for_1).otherwise(weight_for_0),
    )

    return train, test


# +
from pyspark.ml import PipelineModel


def save_model(
    model,
    test_data: "pyspark.sql.DataFrame" = None,
    preprocessed_trips_df: "pyspark.sql.DataFrame" = None,
    path: str = "hdfs:///user/com-490/group/E1/lr_pipeline_model",
):
    """
    Save the trained pipeline model and optionally the test dataset to disk.

    Args:
        model: Trained Spark ML pipeline model.
        test_data (DataFrame, optional): Test data to be saved.
        path (str): Directory path where the model and test data will be saved.
    """
    print(f"Saving model to {path}...")
    model.write().overwrite().save(path)
    print("Model saved successfully.")

    if test_data is not None:
        test_data_path = f"{path}_test_data"
        print(f"Saving test data to {test_data_path}...")
        test_data.write.mode("overwrite").parquet(test_data_path)
        print("Test data saved successfully.")

    if preprocessed_trips_df is not None:
        preprocessed_trips_df_path = f"{path}_preprocessed_trips"
        print(f"Saving test data to {preprocessed_trips_df_path}...")
        preprocessed_trips_df.write.mode("overwrite").parquet(
            preprocessed_trips_df_path
        )
        print("preprocessed_trips_df saved successfully.")


# -


def load_model(
    query_informations: dict,
    path: str = "hdfs:///user/com-490/group/E1/lr_pipeline_model",
) -> tuple:
    """Load a previously saved pipeline model and test data from disk.

    Args:
        query_informations (dict): Contains Spark session and other necessary
                                    information.
        path (str): Directory path from which the model and test data will be loaded.

    Returns:
        tuple: (PipelineModel, None, test_data)
    """
    spark = query_informations.get("spark")

    print(f"Loading model from {path}...")
    model = PipelineModel.load(path)
    print("Model loaded successfully.")

    test_data_path = f"{path}_test_data"
    print(f"Loading test data from {test_data_path}...")
    test_data = spark.read.parquet(test_data_path)
    print("Test data loaded successfully.")

    preprocessed_trips_df_path = f"{path}_preprocessed_trips"
    print(f"Loading trips data from {preprocessed_trips_df_path}...")
    preprocessed_trips_df = spark.read.parquet(preprocessed_trips_df_path)
    print("preprocessed_trips_df loaded successfully.")

    return model, test_data, preprocessed_trips_df


def create_model(
    query_informations: dict,
    path: str = "hdfs:///user/com-490/group/E1/lr_pipeline_model",
) -> tuple:
    print("Preparing weather data...")
    weather_df = prepare_weather_data(query_informations)
    weather_df.cache()

    print("Preparing trips data...")
    trips_df = prepare_trips_data(query_informations)
    trips_df.cache()

    # Merge the trips and weather data
    trips_df = trips_df.join(
        weather_df,
        (F.col("hour") == F.col("weather_hour"))
        & (F.col("month") == F.col("weather_month"))
        & (F.dayofmonth("operating_day") == F.col("weather_day")),
        how="left",
    )

    trips_df = trips_df.withColumn(
        "is_raining", (F.col("precip_hrly") > 0).cast("int")
    ).withColumn(
        "is_good_temp", ((F.col("temp") >= 15) & (F.col("temp") <= 25)).cast("int")
    )

    # Add cyclical hour encoding
    trips_df = trips_df.withColumn(
        "hour_sin", F.sin(2 * math.pi * F.col("hour") / 24)
    ).withColumn("hour_cos", F.cos(2 * math.pi * F.col("hour") / 24))

    # Select features
    features_df = trips_df.select(
        "hour_sin",
        "hour_cos",
        "weekday",
        "month",
        "is_raining",
        "delay_class",
        "transport",
        "historical_avg_delay",
        "is_good_temp",
    ).dropna()

    features_df.cache()

    train, test = prepare_train_test_split(features_df)
    train.cache()
    test.cache()

    preprocessing_stages = [
        # String indexing and one-hot for transport
        StringIndexer(
            inputCol="transport", outputCol="transport_index", handleInvalid="keep"
        ),
        OneHotEncoder(
            inputCol="transport_index",
            outputCol="transport_ohe",
            handleInvalid="keep",
            dropLast=False,
        ),
        # String indexing and one-hot for weekday
        StringIndexer(
            inputCol="weekday", outputCol="weekday_index", handleInvalid="keep"
        ),
        OneHotEncoder(
            inputCol="weekday_index",
            outputCol="weekday_ohe",
            handleInvalid="keep",
            dropLast=False,
        ),
        # String indexing and one-hot for month
        StringIndexer(inputCol="month", outputCol="month_index", handleInvalid="keep"),
        OneHotEncoder(
            inputCol="month_index",
            outputCol="month_ohe",
            handleInvalid="keep",
            dropLast=False,
        ),
        # Assemble numerical features including sin/cos of hour
        VectorAssembler(
            inputCols=[
                "hour_sin",
                "hour_cos",
                "is_raining",
                "is_good_temp",
                "historical_avg_delay",
            ],
            outputCol="unscaled_features",
        ),
        # Scale numerical features
        StandardScaler(
            inputCol="unscaled_features",
            outputCol="scaled_features",
            withMean=True,
            withStd=True,
        ),
        # Final feature assembler
        VectorAssembler(
            inputCols=["transport_ohe", "weekday_ohe", "month_ohe", "scaled_features"],
            outputCol="features",
        ),
    ]

    # We tried different type of models but logistic regression was the best
    lr = LogisticRegression(featuresCol="features", labelCol="delay_class")
    lr_pipeline = Pipeline(stages=preprocessing_stages + [lr])
    lr_model = lr_pipeline.fit(train)

    return lr_model, train, test, trips_df


# +
def get_tf_np(predictions: "pyspark.sql.DataFrame") -> tuple:
    """
    Extract true positives, false positives, false negatives, and true negatives
    from the predictions DataFrame.
    Args:
        predictions (pyspark.sql.DataFrame): DataFrame containing predictions and 
                                                true labels.
    Returns:
        tuple: (true positives, false positives, false negatives, true negatives)
    """
    confusion = predictions.groupBy("delay_class", "prediction").count().collect()
    tp = [
        row["count"]
        for row in confusion
        if row["delay_class"] == 1 and row["prediction"] == 1
    ][0]
    fp = [
        row["count"]
        for row in confusion
        if row["delay_class"] == 0 and row["prediction"] == 1
    ][0]
    fn = [
        row["count"]
        for row in confusion
        if row["delay_class"] == 1 and row["prediction"] == 0
    ][0]
    tn = [
        row["count"]
        for row in confusion
        if row["delay_class"] == 0 and row["prediction"] == 0
    ][0]
    return tp, fp, fn, tn

def print_metrics(tp: float, fp: float, fn: float, tn: float) -> None:
    """
    Print various evaluation metrics based on true positives, false positives,
    false negatives, and true negatives.
    Args:
        tp (float): True Positives
        fp (float): False Positives
        fn (float): False Negatives
        tn (float): True Negatives
    """

    accuracy = (tp + tn) / (tp + tn + fn + fp)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * (precision * recall) / (precision + recall)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision:  {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Specificity :    {specificity:.4f}")
    print(f"F1 Score:    {f1:.4f}")


# -


def show_model_results(model, test) -> None:
    """Function to show the results of the proposed model

    Args:
        model : trained model
        test: DataFrame containing the test data
    """
    lr_predictions = model.transform(test)
    lr_tp, lr_fp, lr_fn, lr_tn = get_tf_np(lr_predictions)

    print("Logistic Regression:")
    print_metrics(lr_tp, lr_fp, lr_fn, lr_tn)
    cm_lr = np.array([[lr_tp, lr_fn], [lr_fp, lr_tn]])
    ConfusionMatrixDisplay(
        confusion_matrix=cm_lr, display_labels=["late", "on_time"]
    ).plot()

    evaluator = BinaryClassificationEvaluator(
        labelCol="delay_class",
        metricName="areaUnderPR",  # Better suited for imbalanced data
    )
