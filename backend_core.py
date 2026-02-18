#PHALANX

#Importing Useful libraries 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import sklearn.metrics as metrics



#Loading & Understanding Data 
df=pd.read_csv("c:/Users/KIIT/OneDrive/Desktop/PHLANX/Dataset/phlanx_combined_dataset.csv") #Data Collection Done + we used the absolute path to avoid path issues
#print(df.head())
#print(df.info())
#print(df.describe()) #Data Understanding Done 
#Conclusion of Data Understanding: Energy_demand and Solar_generation at night =0 {Correct}

#Data Visualization
avg_edemand=df.groupby("hour")["energy_demand"].mean() 
avg_solar_available=df.groupby("hour")["solar_generation"].mean()

'''plt.figure()

plt.subplot(1, 3, 1)
plt.scatter(avg_edemand.index,avg_edemand.values)
plt.xlabel("Hour of Day")
plt.ylabel("Average Energy Demand")
plt.title("Average Energy Demand vs Hour of Day")

plt.subplot(1, 3, 2)
plt.scatter(avg_solar_available.index,avg_solar_available.values)
plt.xlabel("Hour of Day")
plt.ylabel("Average Solar Generation")
plt.title("Average Solar Generation vs Hour of Day")

plt.subplot(1, 3, 3)
plt.scatter(df["solar_generation"],df["energy_demand"])
plt.xlabel("Solar Generation")
plt.ylabel("Energy Demand")
plt.title("Energy Demand vs Solar Generation Scatter Plot")

plt.suptitle("Data Visualization")
#plt.tight_layout()
plt.show()''' #Data Visualization Done (Commented out to avoid runtime issues)

#Data Preprocessing 
 #check for missing values
df=df.dropna(subset=["energy_demand"])
df["solar_generation"]=df["solar_generation"].fillna(df["solar_generation"].mean())
df["air_temperature"]=df["air_temperature"].fillna(df["air_temperature"].mean())
df["cloud_coverage"]=df["cloud_coverage"].fillna(df["cloud_coverage"].mean())

 #drop irrelevant columns
df=df.drop(columns=["timestamp","building_id"])
 
 #fix data types
df["hour"]=df["hour"].astype(int)
df["energy_demand"]=df["energy_demand"].astype(float)
df["solar_generation"]=df["solar_generation"].astype(float)
df["air_temperature"]=df["air_temperature"].astype(float)
df["cloud_coverage"]=df["cloud_coverage"].astype(float)

 #aggregate site and hour level data
df=df.groupby(['site_id',"hour"]).agg({
    "energy_demand":"sum", #We sum total energy/solar demand from a site and not mean as a site contains many buildings and aggregate of that site will summation of all demands
    "solar_generation":"sum",
    "air_temperature":"mean", #phalanx decision
    "cloud_coverage":"mean"  #phalanx decision 

}).reset_index() #series data with site_id and hour as index converted to dataframe using reset_index()

#Feature Engineering 
X=df[["site_id","hour","air_temperature","cloud_coverage"]]
Y=df[["energy_demand","solar_generation"]]
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

#Model Development
 #1. Randomforest Regressor {Yuvraj's Model}
demand_m1=RandomForestRegressor(n_estimators=100, random_state=42)
solar_m1=RandomForestRegressor(n_estimators=100, random_state=42) 
Y_train_energy = Y_train["energy_demand"]
Y_train_solar = Y_train["solar_generation"] 
demand_m1.fit(X_train,Y_train_energy)
solar_m1.fit(X_train,Y_train_solar)
y_pred_energy=demand_m1.predict(X_test) #phalanx decision
y_pred_solar=solar_m1.predict(X_test) #phalanx decision
#print(y_pred_energy)
#m1 metrics {Yuvraj's Model}
mape_energy=metrics.mean_absolute_percentage_error(Y_test["energy_demand"],y_pred_energy)
mape_solar=metrics.mean_absolute_percentage_error(Y_test["solar_generation"],y_pred_solar)
r2_energy=metrics.r2_score(Y_test["energy_demand"],y_pred_energy)
r2_solar=metrics.r2_score(Y_test["solar_generation"],y_pred_solar)


#print("R2 Score for Energy Demand Prediction:",r2_energy)
#print("R2 Score for Solar Generation Prediction:",r2_solar)

#print("MAPE for Energy Demand Prediction:",mape_energy)
#print("MAPE for Solar Generation Prediction:",mape_solar)

#R2 Score for Energy Demand Prediction: 0.9925180919760002
#R2 Score for Solar Generation Prediction: 0.9259875992874668
#MAPE for Energy Demand Prediction: 0.0428296199264225
#MAPE for Solar Generation Prediction: 3.8899892432286397e+18 {This is huge because solar generation at night is 0 and MAPE calculation involves divison by true value}

 #2. Linear Regression {Shubhrojit's Model}
'''from sklearn import linear_model
demand_m2 = linear_model.LinearRegression()
solar_m2 = linear_model.LinearRegression()
Y_train_energy = Y_train["energy_demand"]
Y_train_solar = Y_train["solar_generation"]
demand_m2.fit(X_train,Y_train_energy)
solar_m2.fit(X_train,Y_train_solar)
#m2.coef_
#m2.intercept_
y_pred_energy=demand_m2.predict(X_test)
y_pred_solar=solar_m2.predict(X_test)
#m2 check {Shubhrojit's Model}
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
y_true_energy = Y_test["energy_demand"]
y_true_solar = Y_test["solar_generation"]

# Energy demand metrics
mse_energy = mean_squared_error(y_true_energy, y_pred_energy)
mae_energy = mean_absolute_error(y_true_energy, y_pred_energy)
r2_energy = r2_score(y_true_energy, y_pred_energy)
print(mse_energy, mae_energy, r2_energy)
#6896343741024.701 3415543.030362235 0.0010022865980043871
# Solar generation metrics
mse_solar = mean_squared_error(y_true_solar, y_pred_solar)
mae_solar = mean_absolute_error(y_true_solar, y_pred_solar)
r2_solar = r2_score(y_true_solar, y_pred_solar)
print(mse_solar, mae_solar, r2_solar)'''
#15234520278355.908 2787690.429839694 -0.022416726565274825

#linear regression is not capturing the demand pattern at all.


#Model Optimization 
def  Phalanx_decision(per_unit_grid_cost,per_unit_co2_emission,y_pred_solar,y_pred_energy):
    renewable_used=np.minimum(y_pred_solar,y_pred_energy)
    grid_used=y_pred_energy-renewable_used
    Money_saved=renewable_used*per_unit_grid_cost
    co2_saved=renewable_used*per_unit_co2_emission
    return{
        "Predicted Solar Energy ": y_pred_solar,
        "Predicted Energy Demand": y_pred_energy,
        "Money Saved": Money_saved,
        "CO2 Saved": co2_saved,
        "Grid Used": grid_used,
        "Renewable Used": renewable_used,
        "AirTemp": X_test["air_temperature"].values,
        "Renewable Percentage": (renewable_used/y_pred_energy)*100
    }
#print(Phalanx_decision(0.1,0.5,y_pred_solar,y_pred_energy) )
#PHALANX Decision Function Done

