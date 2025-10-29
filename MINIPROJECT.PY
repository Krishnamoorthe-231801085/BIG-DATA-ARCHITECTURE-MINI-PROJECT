from pyspark.sql import SparkSession
from pyspark.sql.functions import col, year, month, to_date, when
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression 
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import sys
import os
import gc
UC_CATALOG = "workspace"
UC_SCHEMA = "default"
UC_VOLUME_NAME = "farm_volume"
FILE_NAME = "India_Farm_to_Market_Supply_Chain.csv"
UC_VOLUME_ROOT = f"/Volumes/{UC_CATALOG}/{UC_SCHEMA}/{UC_VOLUME_NAME}"
data_path = f"{UC_VOLUME_ROOT}/{FILE_NAME}"
spark = SparkSession.builder.appName("FarmToMarketUnityCatalog").getOrCreate()
print("Spark Session initialized.")
ML_TEMP_DIR = f"{UC_VOLUME_ROOT}/ml_temp_cache"
os.environ['SPARKML_TEMP_DFS_PATH'] = ML_TEMP_DIR
print(f"Set SPARKML_TEMP_DFS_PATH environment variable to: {ML_TEMP_DIR}")
print(f"Attempting to load data from Unity Catalog path: {data_path}")
try:
    df = spark.read.csv(data_path, header=True, inferSchema=True)
except Exception as e:

    print(f"\nFATAL ERROR: Failed to load data from the Unity Catalog Volume path.")
    print(f"Please ensure the file '{FILE_NAME}' is located exactly in the root of the Volume at: {UC_VOLUME_ROOT}", file=sys.stderr)
    print(f"Underlying Error: {e}", file=sys.stderr)
    sys.exit(1)

print("✅ Dataset loaded successfully from Unity Catalog Volume")
df.printSchema()
df = df.withColumn("Date", to_date(col("Date"), "yyyy-MM-dd"))
df = df.withColumn("Year", year(col("Date")))
df = df.withColumn("Month", month(col("Date")))

numeric_cols = ["Yield_Tons", "Farm_Gate_Price", "Market_Arrival_Tons",
                "Wholesale_Price", "Retail_Price", "Transport_Cost",
                "Post_Harvest_Loss_Percent", "Distance_km"]

print("Starting data cleaning and imputation...")
for c in numeric_cols:
    try:

        median_val = df.approxQuantile(c, [0.5], 0.1)[0]
    except IndexError:
    
        median_val = 0.0
    
    df = df.withColumn(c, when(col(c).isNull(), median_val).otherwise(col(c)).cast(DoubleType()))

categorical_cols = ["State", "District", "Crop", "Market_Name"]
for c in categorical_cols:
    df = df.withColumn(c, when(col(c).isNull(), "Unknown").otherwise(col(c)))

df = df.withColumn("Farm_Retail_Spread", col("Retail_Price") - col("Farm_Gate_Price"))
df = df.withColumn("Arrival_to_Yield_Ratio", col("Market_Arrival_Tons") / (col("Yield_Tons") + 1e-6))
print("Data cleaning and feature engineering complete.")
target = "Retail_Price"
cat_features = ["State", "Crop", "Market_Name"]
num_features = ["Yield_Tons", "Farm_Gate_Price", "Market_Arrival_Tons", "Wholesale_Price",
                "Transport_Cost", "Post_Harvest_Loss_Percent", "Distance_km", "Year", "Month",
                "Farm_Retail_Spread", "Arrival_to_Yield_Ratio"]
print("Building ML Pipeline...")
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_features]
encoders = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe") for c in cat_features]
assembler = VectorAssembler(inputCols=[f + "_ohe" for f in cat_features] + num_features, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)


lr = LinearRegression(labelCol=target, featuresCol="features", predictionCol="prediction")

pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler, lr]) 
print("ML Pipeline built.")
print("Splitting data into training (80%) and testing (20%)....")
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("Starting Cross-Validation training...")

from pyspark.sql import SparkSession
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import LinearRegression
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler

spark = SparkSession.builder.appName("FarmToMarketUnityCatalog").getOrCreate() 

target = "Retail_Price"
cat_features = ["State", "Crop", "Market_Name"]
num_features = ["Yield_Tons", "Farm_Gate_Price", "Market_Arrival_Tons", "Wholesale_Price",
                "Transport_Cost", "Post_Harvest_Loss_Percent", "Distance_km", "Year", "Month",
                "Farm_Retail_Spread", "Arrival_to_Yield_Ratio"]


indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_features]
encoders = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe") for c in cat_features]
assembler = VectorAssembler(inputCols=[f + "_ohe" for f in cat_features] + num_features, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
lr = LinearRegression(labelCol=target, featuresCol="features", predictionCol="prediction")
pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler, lr])

import gc
if 'cvModel' in locals() and cvModel is not None:
    print("Clearing previous cvModel object reference.")
    del cvModel
if 'preds' in locals() and preds is not None:
    print("Clearing previous predictions object.")
    del preds
    
print("Relying on Spark's automatic garbage collection for DataFrames.")

gc.collect()

paramGrid = ParamGridBuilder().addGrid(lr.regParam, [0.1]).build()
evaluator = RegressionEvaluator(labelCol=target, predictionCol="prediction", metricName="rmse")
cv = CrossValidator(estimator=pipeline, estimatorParamMaps=paramGrid, evaluator=evaluator, numFolds=3)
cvModel = cv.fit(train_df)
print("Model training complete.")
from pyspark.sql import SparkSession 
from pyspark.ml.evaluation import RegressionEvaluator 
spark = SparkSession.builder.appName("FarmToMarketUnityCatalog").getOrCreate()
print("Generating predictions on test set and evaluating...")
preds = cvModel.transform(test_df)
preds.select("Crop", "State", "Retail_Price", "prediction").show(10)

rmse = evaluator.evaluate(preds)
r2 = RegressionEvaluator(labelCol=target, predictionCol="prediction", metricName="r2").evaluate(preds)
print(f"--- Model Evaluation ---")
print(f"RMSE (Root Mean Squared Error): {rmse:.2f}")
print(f"R2 (Coefficient of Determination): {r2:.3f}")
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("FarmToMarketUnityCatalog").getOrCreate()
model_save_path = f"{UC_VOLUME_ROOT}/models/farm_to_market_lr" 
predictions_save_path = f"{UC_VOLUME_ROOT}/predictions"

print(f"Saving best model to: {model_save_path}")
cvModel.bestModel.write().overwrite().save(model_save_path)

print(f"Saving predictions CSV to: {predictions_save_path}")
preds.select("Date","State","District","Crop","Market_Name","Retail_Price","prediction") \
    .coalesce(1).write.mode("overwrite").option("header",True).csv(predictions_save_path)
    
print("✅ Model and predictions saved successfully to Unity Catalog Volume")
df.show(5)
