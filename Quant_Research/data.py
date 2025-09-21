import pandas as pd

train_1 = pd.read_csv("Quant_Research/data/train.csv")
train_new = pd.read_csv("Quant_Research/data/train_new.csv")
test_1 = pd.read_csv("Quant_Research/data/test.csv")
test_new = pd.read_csv("Quant_Research/data/test_new.csv")

TRAIN = pd.concat([train_1, train_new])
TEST = pd.concat([test_1, test_new])

TRAIN.to_csv("Train_proper", index=False)
TEST.to_csv("Test_proper", index=False)
