import pandas as pd
import numpy as np
import math

train_data = pd.read_csv("C:/Users/Phil6/OneDrive - King's College London/Desktop/quantchallenge-starter-main/research/data/train.csv")
test_data = pd.read_csv("C:/Users/Phil6/OneDrive - King's College London/Desktop/quantchallenge-starter-main/research/data/test.csv")

#Calculating correlation and the equation

Y1_correlation = {}
temp = 0
for i in range(65, 65+14):
    #format: "A": [weight, [gradient, constant]]
    weight = 1/(math.cos(train_data[chr(i)].corr(train_data['Y1'])*math.pi/2)**2)-1
    Y1_correlation[chr(i)] = [weight, list(np.polyfit(train_data[chr(i)], train_data['Y1'], 1))]
    temp += weight

for i in range(65, 65+14):
    Y1_correlation[chr(i)][0]/=temp

Y2_correlation = {}
temp = 0
for i in range(65, 65+14):
    #format: "A": [weight, [gradient, constant]]
    weight = 1/(math.cos(train_data[chr(i)].corr(train_data['Y2'])*math.pi/2)**2)-1
    Y2_correlation[chr(i)] = [weight, list(np.polyfit(train_data[chr(i)], train_data['Y2'], 1))]
    temp += weight

for i in range(65, 65+14):
    Y2_correlation[chr(i)][0]/=temp

#predicting values
Y1_pred = []
Y2_pred = []
for rows in range(0, 15996):
    current_Y1 = 0
    current_Y2 = 0
    for features in range(65, 65+14):
        temp = Y1_correlation[chr(features)]
        current_Y1 += temp[0]*(temp[1][0]*test_data[chr(features)][rows] + temp[1][1])
        temp = Y2_correlation[chr(features)]
        current_Y2 += temp[0]*(temp[1][0]*test_data[chr(features)][rows] + temp[1][1])
    Y1_pred.append(current_Y1)
    Y2_pred.append(current_Y2)


submission = pd.DataFrame({
    "id": np.arange(1, 15997),
    "Y1": Y1_pred,
    "Y2": Y2_pred
})

submission.to_csv("Submission_RL.csv", index = False, float_format="%.6f")