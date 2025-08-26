import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report



#preprocessing
colors = sns.color_palette("colorblind")

train=pd.read_csv("D:\\7th SEM\\AI LAB\\Project\\store-sales-time-series-forecasting\\train.csv")
#display(train)
test=pd.read_csv("D:\\7th SEM\\AI LAB\\Project\\store-sales-time-series-forecasting\\test.csv")
#display(test)

def date_type(df):
    '''change the date column in a data frame to datetime'''
    df = df.copy()
    df['date']= pd.to_datetime(df['date'])
    return df

train=date_type(train)
test=date_type(test)

def extract_datetime_features(df):
    '''Extracting some datetime features 
    like year, month, day of month, and day of week'''
    df = df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['dayOfMonth'] = df['date'].dt.day
    df['dayOfWeek'] = df['date'].dt.dayofweek
    return df

train=extract_datetime_features(train)
test=extract_datetime_features(test)


# Plot the time series as a scatter plot
plt.figure(figsize=(12, 6))  # Adjust the figure size as needed
plt.scatter(train['date'], train['sales'], label='Sales', marker='o', s=10)
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales by the date')
plt.legend()
plt.grid(True)
plt.show()


# for specific range of dates
df = train.copy()
df = df[df['date']>='01-01-2017']

# Plot the time series as a scatter plot
plt.figure(figsize=(12, 6))  # Adjust the figure size as needed
plt.scatter(df['date'], df['sales'], label='Sales', marker='o', s=10)
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales by the date')
plt.legend()
plt.grid(True)
plt.show()



df=pd.concat([train, test]).reset_index(drop=True)
#display(df)

# read dataframes
holidays = pd.read_csv("D:\\7th SEM\\AI LAB\\Project\\store-sales-time-series-forecasting\\holidays_events.csv")
oil = pd.read_csv("D:\\7th SEM\\AI LAB\\Project\\store-sales-time-series-forecasting\\oil.csv")

# transfer date to datetime type
holidays=date_type(holidays)
oil.isna().sum()


oil=date_type(oil)

# show dataframes
#display(holidays)
#display(oil)

# get rid of unnecessary columns
holidays.drop(columns=['description','locale_name'], inplace=True) # locale_name for now until we check stores dataset
holidays.isna().sum()
oil.isna().sum()

oil[oil['dcoilwtico'].isna()]

def plot_oil_with_nan(oil):
    '''To Plot oil prices with nan as 0 and not changing real oil dataframe'''
    # copy oil so its private var and wont change real oil dataframe
    oil = oil.copy()
    
    # Fill NaN values in 'dcoilwtico' with a specified value, e.g., 0
    oil['dcoilwtico'].fillna(0, inplace=True)

    # Plot the 'date' against 'dcoilwtico' as a line graph
    plt.figure(figsize=(12, 6))
    plt.plot(oil['date'], oil['dcoilwtico'], label='Crude Oil Price')
    plt.xlabel('Date')
    plt.ylabel('Crude Oil Price')
    plt.title('Crude Oil Price Time Series')
    plt.legend()
    plt.grid(True)
    plt.show()

plot_oil_with_nan(oil)

oil['dcoilwtico'].fillna(method='ffill', inplace=True)
oil['dcoilwtico'].fillna(method='bfill', inplace=True)

# Plot the 'date' against 'dcoilwtico' as a line graph
plt.figure(figsize=(12, 6))
plt.plot(oil['date'], oil['dcoilwtico'], label='Crude Oil Price')
plt.xlabel('Date')
plt.ylabel('Crude Oil Price')
plt.title('Crude Oil Price Time Series')
plt.legend()
plt.grid(True)
plt.show()

df = df.merge(holidays,how='left',on='date')
#display(df)

df = df.merge(oil,how='left',on='date')
#display(df)

def get_unique(df,column_name):
    '''Get the all values and the count for specific column'''
    unique_values_count = df[column_name].nunique()
    unique_values = df[column_name].unique()

    print(f"Number of unique values in {column_name}: {unique_values_count}")
    print("Unique values:")
    for value in unique_values:
        print(value)

df = pd.get_dummies(df, columns=['family'], dummy_na=False, prefix='family')

df = pd.get_dummies(df, columns=['type'], dummy_na=False, prefix='holidayType')
df = pd.get_dummies(df, columns=['locale'], dummy_na=False, prefix='holidayLocale')
df = pd.get_dummies(df, columns=['transferred'], dummy_na=False, prefix='holidayTransferred')


df.isna().sum()

new_oil=df[['date','dcoilwtico']].drop_duplicates(subset='date', keep="first").reset_index(drop=True)
print(new_oil.shape)
print(new_oil.isna().sum())

new_oil['dcoilwtico'].fillna(method='ffill', inplace=True)
new_oil['dcoilwtico'].fillna(method='bfill', inplace=True)

# Plot the 'date' against 'dcoilwtico' as a line graph
plt.figure(figsize=(12, 6))
plt.plot(new_oil['date'], new_oil['dcoilwtico'], label='Crude Oil Price')
plt.xlabel('Date')
plt.ylabel('Crude Oil Price')
plt.title('Crude Oil Price Time Series')
plt.legend()
plt.grid(True)
plt.show()

print(new_oil.isna().sum())


df=df.drop(columns=['dcoilwtico']) # remove the old column from df before merging with the new_oil
df = df.merge(new_oil,how='left',on='date')
df

print(f'Before removing duplicates {df.shape}')
df[df['id'].duplicated(keep='first')]
df[df['id'].duplicated(keep=False)]

boolean_columns = [
    'holidayType_Additional',
    'holidayType_Bridge',
    'holidayType_Event',
    'holidayType_Holiday',
    'holidayType_Transfer',
    'holidayType_Work Day',
    'holidayLocale_Local',
    'holidayLocale_National',
    'holidayLocale_Regional',
    'holidayTransferred_False',
    'holidayTransferred_True'
]

# Group by 'id' and take the union of the boolean columns
df_grouped = df.groupby('id')[boolean_columns].max().reset_index()

# Take the first occurrence of non-boolean columns
non_boolean_columns = [col for col in df.columns if col not in boolean_columns]
non_boolean_columns.remove('id')
df_non_boolean = df.groupby('id')[non_boolean_columns].first().reset_index()

# Merge the non-boolean and boolean DataFrames
df = pd.merge(df_non_boolean, df_grouped, on='id')

df[df['id'].duplicated(keep=False)]
print(f'After removing duplicates {df.shape}')


# Set the figure size
plt.figure(figsize=(12, 6))

# Define a condition for the colors
condition = (df['holidayTransferred_True'] == False) & (df['holidayTransferred_False'] == False)

# Plot the points in blue if the condition is met, and red otherwise
plt.scatter(
    df[condition]['date'], df[condition]['sales'],
    label='Non Holidays sales', marker='o', s=10, color='blue'
)
plt.scatter(
    df[~condition]['date'], df[~condition]['sales'],
    label='Holidays sales', marker='o', s=10, color='red'
)

# Set labels, title, legend, and grid
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales by the Date')
plt.legend()
plt.grid(True)

# Show the plot
plt.show()

train = df[df['date']<='15-08-2017'].reset_index(drop=True)
test = df[df['date']>'15-08-2017'].reset_index(drop=True)

# Drop the 'id' column
train.drop('id', axis=1, inplace=True)

# Define the date for the split
split_date = '2017-08-01' # we got 15 days only for val since our test set is 16 days only

# Create training and validation sets
train_set = train[train['date'] < split_date]
val_set = train[train['date'] >= split_date]

train_set.drop('date', axis=1, inplace=True)
val_set.drop('date', axis=1, inplace=True)

# Define X and y for training and validation
X_train = train_set.drop('sales', axis=1)  # Features for training
y_train = train_set['sales']  # Target for training
X_val = val_set.drop('sales', axis=1)  # Features for validation
y_val = val_set['sales']  # Target for validation

test_set_date = test.copy().drop('sales', axis=1)

X_test=test.drop(['id','sales','date'], axis=1)
print(X_test)

from sklearn.preprocessing import StandardScaler

# Initialize the StandardScaler
scaler = StandardScaler()

# Fit the scaler on X_train and transform X_train
X_train = scaler.fit_transform(X_train)

# Use the same scaler to transform X_val and X_test
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
print(X_test)

import xgboost as xgb

# reg = xgb.XGBRegressor(n_eastimators=1000,early_stopping_rounds=50,learning_rate=0.1)
# reg.fit(X_train,y_train,
#        eval_set=[(X_train,y_train),(X_val,y_val)],
#        verbose=10)


# # Get feature importances
# feature_importances = reg.feature_importances_

# # Assuming you have a DataFrame named "train" and you want to exclude the 'date' and 'sales' columns
# # Get the feature names (column names) from the DataFrame
# feature_names = train.drop(columns=['date', 'sales']).columns

# # Create a DataFrame for easier plotting
# importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})

# # Sort the features by importance in descending order
# importance_df = importance_df.sort_values(by='Importance', ascending=False)

# # Select only the top 8 features
# top_8_features = importance_df.head(8)

# # Create a bar plot to visualize feature importances for the top 8 features
# plt.figure(figsize=(10, 6))
# plt.barh(top_8_features['Feature'], top_8_features['Importance'])
# plt.xlabel('Importance')
# plt.ylabel('Feature')
# plt.title('Top 8 Feature Importances')
# plt.show()


# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# # Ensure that the data types are appropriate (e.g., float32)
# X_train = X_train.astype(np.float32)
# X_val = X_val.astype(np.float32)
# y_train = y_train.astype(np.float32)
# y_val = y_val.astype(np.float32)

# Define the deep learning model
model = keras.Sequential([
    layers.Input(shape=X_train.shape[1]),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

# # Compile the model with a suitable loss function and optimizer
model.compile(optimizer='adam', loss='mean_squared_error')  # You can adjust the loss function

# Train the model
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, verbose=1)

model.save('dnn.h5')
print('Model saved')
model = keras.models.load_model("D:\\7th SEM\\AI LAB\\Project\\dnn.h5")
#y_test_pred.shape

# 1. Make predictions on X_test
# y_test_pred = reg.predict(X_test)

X_test1=X_test.astype(np.float32)
y_test_pred = model.predict(X_test1)


from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


# Assuming y_val contains the true sales values and y_test_pred contains the predicted sales values
y_test_pred = y_test_pred[:len(y_val)]
# Evaluate Mean Squared Error (MSE)
mse = mean_squared_error(y_val, y_test_pred)
print(f'Mean Squared Error (MSE): {mse}')

# Evaluate R-squared (R2) score
r2 = r2_score(y_val, y_test_pred)
print(f'R-squared (R2) Score: {r2}')

print("Classification Report:\n", classification_report(y_val, y_test_pred))

# Evaluate accuracy
accuracy = accuracy_score(y_val, y_test_pred)
print(f'Accuracy: {accuracy}')

# Display the confusion matrix
conf_matrix = confusion_matrix(y_val, y_test_pred)
print("Confusion Matrix:\n", conf_matrix)


# 2. Create a new dataframe with id and sales predictions

# Assuming test dataframe has an 'id' column
predictions_df = pd.DataFrame({'id': test['id'], 'sales': y_test_pred.flatten()})

# 3. Optionally, ensure non-negative sales predictions (adjust as needed)
predictions_df['sales'] = predictions_df['sales'].clip(lower=0)  # Clip negative values to 0

# Display the predicti# Display the predictions dataframe
print(predictions_df)
test_set_date=test_set_date.merge(predictions_df,how='left',on='id')

# Plot the "train" dataframe in blue
plt.figure(figsize=(12, 6))
plt.scatter(train['date'], train['sales'], label='Train Sales', marker='o', s=10, c='blue')

# Plot the "test_set_date" dataframe in red
plt.scatter(test_set_date['date'], test_set_date['sales'], label='Test Sales', marker='o', s=10, c='red')

plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales by Date')
plt.legend()
plt.grid(True)
plt.show()