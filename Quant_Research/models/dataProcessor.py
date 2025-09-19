import pandas as pd


def divide_data(train=0.8, val=0.1):
    df = pd.read_csv("../data/train.csv")

    data = df.to_numpy()

    train_num = int(train * data.shape[0])
    val_num = int(val * data.shape[0])

    train_data = data[:train_num, :]
    val_data = data[train_num:train_num+val_num, :]
    test_data = data[train_num+val_num:, :]

    x_train, y_train = train_data[:, :-2], train_data[:, -2:]
    x_val, y_val = val_data[:, :-2], val_data[:, -2:]
    x_test, y_test = test_data[:, :-2], test_data[:, -2:]

    return x_train, y_train, x_val, y_val, x_test, y_test
