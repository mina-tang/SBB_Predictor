# +
# -*- coding: utf-8 -*-
# -*- authors : Vincent Roduit, Mina Tang, Sophie Strebel, Florian Comte,
#                 Mathieu Lemoine -*-
# -*- date : 2025-05-28 -*-
# -*- python version : 3.10.4 -*-
# -*- Description: Functions to set Spark context and other settings -*-
#  +
groupName = "E1"

import os
import warnings

warnings.simplefilter(action="ignore", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="pandas only supports SQLAlchemy connectable .*",
)

# +
import base64 as b64
import json
import time
import re


def getUsername():
    payload = os.environ.get("EPFL_COM490_TOKEN").split(".")[1]
    payload = payload + "=" * (4 - len(payload) % 4)
    obj = json.loads(b64.urlsafe_b64decode(payload))
    if time.time() > int(obj.get("exp")) - 3600:
        raise Exception(
            "Your credentials have expired, please restart your Jupyter Hub server:"
            "File>Hub Control Panel, Stop My Server, Start My Server."
        )
    time_left = int((obj.get("exp") - time.time()) / 3600)
    return obj.get("sub"), time_left


# +
username, validity_h = getUsername()
hadoopFS = os.environ.get("HADOOP_FS")
namespace = "iceberg." + username
sharedNS = "iceberg.com490_iceberg"

if not re.search("[A-Z][0-9]", groupName):
    raise Exception("Invalid group name {groupName}")

print(f"you are: {username}")
print(f"credentials validity: {validity_h} hours left.")
print(f"shared namespace is: {sharedNS}")
print(f"your namespace is: {namespace}")
print(f"your group is: {groupName}")

# +
import trino
from contextlib import closing
from urllib.parse import urlparse
from trino.dbapi import connect
from trino.auth import BasicAuthentication, JWTAuthentication

trinoAuth = JWTAuthentication(os.environ.get("EPFL_COM490_TOKEN"))
trinoUrl = urlparse(os.environ.get("TRINO_URL"))
Query = []

print(f"Warehouse URL: {trinoUrl.scheme}://{trinoUrl.hostname}:{trinoUrl.port}/")

conn = connect(
    host=trinoUrl.hostname,
    port=trinoUrl.port,
    auth=trinoAuth,
    http_scheme=trinoUrl.scheme,
    verify=True,
)

print("Connected!")

# +
from pyspark.sql import SparkSession
import pwd
from random import randrange
import pyspark.sql.functions as F
import sys
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.sql.window import Window

spark = (
    SparkSession.builder.appName(pwd.getpwuid(os.getuid()).pw_name)
    .config("spark.ui.port", randrange(4040, 4440, 5))
    .config("spark.executorEnv.PYTHONPATH", ":".join(sys.path))
    .config(
        "spark.jars",
        f"{hadoopFS}/data/com-490/jars/iceberg-spark-runtime-3.5_2.13-1.6.1.jar",
    )
    .config(
        "spark.sql.extensions",
        "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
    )
    .config("spark.sql.catalog.iceberg", "org.apache.iceberg.spark.SparkCatalog")
    .config("spark.sql.catalog.iceberg.type", "hadoop")
    .config("spark.sql.catalog.iceberg.warehouse", f"{hadoopFS}/data/com-490/iceberg/")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.iceberg.spark.SparkSessionCatalog",
    )
    .config("spark.sql.catalog.spark_catalog.type", "hadoop")
    .config(
        "spark.sql.catalog.spark_catalog.warehouse",
        f"{hadoopFS}/user/{username}/assignment-3/warehouse",
    )
    .config(
        "spark.sql.warehouse.dir",
        f"{hadoopFS}/user/{username}/assignment-3/spark/warehouse",
    )
    .config(
        "spark.eventLog.gcMetrics.youngGenerationGarbageCollectors",
        "G1 Young Generation",
    )
    .config("spark.executor.memory", "6g")
    .config("spark.executor.cores", "4")
    .config("spark.executor.instances", "4")
    .master("yarn")
    .getOrCreate()
)
# -

spark.sql(f"CREATE SCHEMA IF NOT EXISTS spark_catalog.{username}")
spark.sql(f"USE spark_catalog.{username}")
