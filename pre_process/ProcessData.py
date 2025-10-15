import pandas as pd
from os import listdir
from os.path import isfile, join
import time

onlyfiles = [f for f in listdir('RawData\\RawData') if isfile(join('RawData\\RawData', f))]

def process(data_in, data_out):
    dataframe1 = pd.read_csv(f'RawData\\RawData\\{data_in}', header=None)
    dataframe1 = dataframe1.iloc[1:]
    dataframe1.columns = ['QUOTE_UNIXTIME', 'QUOTE_READTIME', 'QUOTE_DATE', 'QUOTE_TIME_HOURS',
                          'UNDERLYING_LAST', 'EXPIRE_DATE', 'EXPIRE_UNIX', 'DTE', 'C_DELTA',
                          'C_GAMMA', 'C_VEGA', 'C_THETA', 'C_RHO', 'C_IV', 'C_VOLUME', 'C_LAST',
                          'C_SIZE', 'C_BID', 'C_ASK', 'STRIKE', 'P_BID', 'P_ASK', 'P_SIZE',
                          'P_LAST', 'P_DELTA', 'P_GAMMA', 'P_VEGA', 'P_THETA', 'P_RHO', 'P_IV',
                          'P_VOLUME', 'STRIKE_DISTANCE', 'STRIKE_DISTANCE_PCT']
    dataframe1.to_csv(f'ProcessedData\\{data_out}')
    del dataframe1


# dataframe1 = pd.read_csv("spx_eod_201501.txt", header = None)
# dataframe1 = dataframe1.iloc[1:]
# dataframe1.columns = ['QUOTE_UNIXTIME', 'QUOTE_READTIME', 'QUOTE_DATE', 'QUOTE_TIME_HOURS',
#     'UNDERLYING_LAST', 'EXPIRE_DATE', 'EXPIRE_UNIX', 'DTE', 'C_DELTA',
#     'C_GAMMA', 'C_VEGA', 'C_THETA', 'C_RHO', 'C_IV', 'C_VOLUME', 'C_LAST',
#     'C_SIZE', 'C_BID', 'C_ASK', 'STRIKE', 'P_BID', 'P_ASK', 'P_SIZE',
#     'P_LAST', 'P_DELTA', 'P_GAMMA', 'P_VEGA', 'P_THETA', 'P_RHO', 'P_IV',
#     'P_VOLUME', 'STRIKE_DISTANCE', 'STRIKE_DISTANCE_PCT']
# dataframe1.to_csv('test3.csv')

start_time = time.time()

count = 1
for name in onlyfiles:
    print(f'Iteration number {count}')
    process(name, f'Batch {count}.csv')
    count += 1

end_time = time.time()

elapsed_time = end_time - start_time
print(f"Elapsed time: {elapsed_time:.2f} seconds")