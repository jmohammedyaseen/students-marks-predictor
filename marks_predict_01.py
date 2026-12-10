#=========================================================
#               STUDENT MARKS PREDICTOR 001
#=========================================================


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score

df = pd.read_csv("data/student_data.csv")

print("=========data set=========")
print(df.head())

print("\ndata set shape")
print(df.shape)

print("data set colums\n")
print(df.columns)

print("data set information\n")
df.info

print("statistical summary\n")
print(df.describe())

plt.scatter(df["hours_studied"],df["marks"])

plt.xlabel("hours_studued")
plt.ylabel("marks")

plt.title("hours studied vs marks")

plt.show()


x = df[["hours_studied"]]
y = df["marks"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state=42)

print("data splitting\n")
print("toatal students:",len(df))
print("training data: ",x_train.shape)
print("testing data",x_test.shape)


model = LinearRegression()

model.fit(x_train,y_train)

print("model trained\n")
print("slope :",model.coef_[0])
print("intercept:",model.intercept_)

new_student = pd.DataFrame({"hours_studied": [7]})
prediction = model.predict(new_student)

print("\n==========marks predictor==========")
print("hours studied:",7)
print("predicted marks :",round(prediction[0],2))

y_predict = model.predict(x_test)

mae = mean_absolute_error(y_test,y_predict)
mse = mean_squared_error(y_test,y_predict)
rmse = root_mean_squared_error(y_test,y_predict)
r2 = r2_score(y_test,y_predict)

print("\n")
print("mean squared error ",mae)
print("mean squared error",mse)
print("root mean squared error",rmse)
print("root squared score ",r2)


comparison = pd.DataFrame({
    "actual marks ":y_test,
    "predicted marks ": y_predict
})

print("actual marks vs predicted marks\n")
print(comparison.head(10))


plt.scatter(x_test["hours_studied"],
            y_test,
            label= "marks"      
            )

plt.plot(x_test["hours_studied"],
         y_predict,
         label="predicted marks"
)

plt.xlabel("hours studied")
plt.ylabel("marks")         
        
         
plt.title("hours studied vs marks")

plt.legend()
plt.show()



print("==========PROJECT COMPLETED==========")

