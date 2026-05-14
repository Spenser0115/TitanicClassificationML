from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator


spark = SparkSession.builder.appName("Assignment5").getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


df = spark.read.csv("Data-Files/CSV/titanic.csv", header=True, inferSchema=True)

df.show()
df.printSchema()
df.columns


# I used some code from our slides and in-class examples 

# Defining our columns
rm_columns= df.select(['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'])

# Dropping NULL values
final_data = rm_columns.na.drop()

final_data.show()

# Converting to numerical indices so the model can run properly
sexIdx = StringIndexer(inputCol='Sex', outputCol='SexIndex')
sexEncode = OneHotEncoder(inputCol='SexIndex', outputCol='SexVec')

embarkIdx = StringIndexer(inputCol='Embarked', outputCol='EmbarkIndex')
embarkEncode = OneHotEncoder(inputCol='EmbarkIndex', outputCol='EmbarkVec')

# Vectorizing our data
assembler = VectorAssembler(inputCols=['Pclass', 'SexVec', 'Age', 'SibSp', 'Parch', 'Fare', 'EmbarkVec'], outputCol='features')

# Creating LR
log_reg = LogisticRegression(featuresCol='features', labelCol='Survived')

# Create pipeline
pipe =Pipeline(stages=[sexIdx, embarkIdx, sexEncode, embarkEncode, assembler, log_reg])

# Splitting into training and test data using our normal split from class
train_data, test_data = final_data.randomSplit([0.7, 0.3], 42)

# Fitting the model
fit_model = pipe.fit(train_data)

# Storing and displaying results
results = fit_model.transform(test_data)
results.show()

# Evaluating the LR model to determine our AUC to compare it to our other model
res = BinaryClassificationEvaluator(rawPredictionCol='prediction', labelCol='Survived')
LR_AUC = res.evaluate(results)
print(f"The AUC for our Logistic Regression model is {LR_AUC}")
# ^^ Not a very good AUC, it's not terrible, but it isn't great either.

# Decision Tree Classification technique:

# Creating DT 
dt = DecisionTreeClassifier(featuresCol='features', labelCol='Survived')

# Create new pipe to fit this model
dt_pipe = Pipeline(stages=[sexIdx, embarkIdx, sexEncode, embarkEncode, assembler, dt])
dt_model = dt_pipe.fit(train_data)

dt_results = dt_model.transform(test_data)
dt_results.show()

# Evaluate model - Find AUC and compare to our LR model
evaluator = BinaryClassificationEvaluator(rawPredictionCol='prediction', labelCol='Survived')
DT_AUC = evaluator.evaluate(dt_results)
print(f"The AUC for our Decision Tree Classifier is {DT_AUC}")

compared_dif = LR_AUC - DT_AUC
print(f"As we can tell, our Logistic Regression model performed better than our Binary Classification Model. The AUC for the LR model was {LR_AUC:.2f}, while the AUC for our DTC was {DT_AUC:.2f}. LR was better by a margin of {compared_dif:.2f}")

# Now we know the better model, so I'm going to analyze our LR model in depth
lr_model = fit_model.stages[5]
coefficients = lr_model.coefficients
intercept = lr_model.intercept

print(f"LR Model coefficients {coefficients}\nLR Model intercept {intercept}")
print("We can tell from the coefficients that Pclass was the column which had the most weight in our predictions")

spark.stop()
