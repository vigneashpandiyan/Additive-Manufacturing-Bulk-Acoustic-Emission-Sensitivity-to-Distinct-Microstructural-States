# -*- coding: utf-8 -*-
"""
Created on Wed Jul 21 15:12:52 2021

@author: srpv
"""

import pandas as pd
import glob
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import cm
plt.rcParams['agg.path.chunksize'] = 100000000
#import matplotlib.pyplot as plt
import ntpath
import re
from scipy import signal
import pywt
import seaborn as sns
import numpy as np; import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker as ticker
import numbers

#%%


#https://stackoverflow.com/questions/7352684/how-to-find-the-groups-of-consecutive-elements-in-a-numpy-array

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
import scipy.signal as signal
from scipy.stats import kurtosis, skew
from scipy.signal import welch, periodogram
from numpy.fft import fftshift, fft
from scipy.signal import find_peaks
import statistics 
from scipy import stats
from collections import Counter
from scipy.stats import entropy
from scipy.signal import hilbert, chirp
from scipy.stats import entropy
import os
#import librosa
print(np.__version__)
from Binary import *
#%% Values to be added
sample_rate=1500000
lowpass = 740000  # Cut-off frequency of the filter
Source_folder1= r'C:\Users\srpv\Desktop\Dynamic transformation\Sample data\1st\channel_0'
Source_folder2= r'C:\Users\srpv\Desktop\Dynamic transformation\Sample data\1st\channel_1'
file_name= "File_1"

parent_dir = r'C:\Users\srpv\Desktop\Dynamic transformation\Sample data'




# Path
path = os.path.join(parent_dir, file_name)

try:
    os.makedirs(path, exist_ok = True)
    print("Directory created....")
except OSError as error:
    print("Directory already exists....")


Channel = file_name +'.bin'
Channel0=(os.path.join(Source_folder1, Channel))
Channel1=(os.path.join(Source_folder2, Channel))


Channel0= load_binary_file (Channel0)

df = pd.DataFrame(Channel0)

df.columns =['Value']

Channel1= load_binary_file (Channel1)

df_1 = pd.DataFrame(Channel1)
df_1.columns =['Value']

reqd_Index = df[df["Value"]>=2.5].index.tolist() #Threshold  
reqd_Index = np.array(reqd_Index)


#%%

def consecutive(data, stepsize=1):
    return np.split(data, np.where(np.diff(data) != stepsize)[0]+1)

#%%
laser_on=consecutive(reqd_Index)
del reqd_Index
rows_computed=0



print("Looping: ", len(laser_on))
features_mat = []


#%%

j=0
for i in laser_on:

    e=len(i)
    # print("Length", e)
    
    e=round(0.1*e) # Giving enough tolerance for stable signal 
    # print("Unstable tolerance length", e)
    
    a=np.amin(i)
    # print("Minimum", a)
    
    a=a+e #starting point with tolerance (lower limit)
    # print("Adjusted Minimum", a)
    
    b=np.amax(i)
    # print("Maximum", b)
    
    b=b-e #stopping point with tolerance
    
    c=df.iloc[a:b]
    
    if (c['Value'] > 2.5).all():
    
        c1=df_1.iloc[a:b]
        arr = c1.to_numpy()
        arr = arr.ravel()
        
        length=len(arr)
        
        print("length", length)
        N=length
        t0=0
        dt=1/sample_rate
        y = np.arange(0, N) * dt + t0  
        
        plt.rcParams.update(plt.rcParamsDefault)
        fig,ax = plt.subplots(figsize=(12, 7))
        title=str(j)+' AE '+'Signal'
        j=j+1
        fig.suptitle(title)
        plt.rc("font", size=8)
        
        ax.plot(y,arr,'#fbab17',linewidth=1.5)
        ax.set_xlabel('Time (sec)',labelpad=5)
        ax.set_xlim(0,0.015)
        graph_2= str(j)+'_'+'AE'+'signal'+'.png' 
        for ax in fig.get_axes():
              ax.label_outer()
        # plt.xlim((0, 40e5))     
        # plt.savefig(graph_2, bbox_inches='tight',dpi=200)
        plt.show()
        

    features_mat.append(arr)
   
featurefile = path + 'Raw'+'.npy'

# classfile = 'Class'+'_'+str(Category)+'_'+ str(window_size)+'_'+ str(exp)+'.npy'



#%%

np.save(featurefile,features_mat, allow_pickle=True)
# np.save(classfile,Class,allow_pickle=True)

def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail 
    #return tail or ntpath.basename(head)

def filter(signal_window):
    
    lowpass_freq = lowpass / (sample_rate / 2) # Normalize the frequency
    b, a = signal.butter(5, lowpass_freq, 'low')
    lowpassfilter = signal.filtfilt(b, a, signal_window)
    return lowpassfilter

def numericalSort(value):
    parts = numbers.split(value)
    parts[1::2] = map(int, parts[1::2])
    return parts

def waterfall_plot(fig,ax,X,Y,Z):
    '''
    Make a waterfall plot
    Input:
        fig,ax : matplotlib figure and axes to populate
        Z : n,m numpy array. Must be a 2d array even if only one line should be plotted
        X,Y : n,m array
    '''
    # Set normalization to the same values for all plots
    norm = plt.Normalize(Z.min().min(), Z.max().max())
    # Check sizes to loop always over the smallest dimension
    
    n,m = Z.shape
    if n>m:
        X=X.T; Y=Y.T; Z=Z.T
        m,n = n,m

    for j in range(n):
        
        # reshape the X,Z into pairs 
        points = np.array([X[j,:], Z[j,:]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)        
        lc = LineCollection(segments, cmap='Spectral', norm=norm)
        
        # Set the values used for colormapping
        lc.set_array((Z[j,1:]+Z[j,:-1])/2)
        lc.set_linewidth(2) # set linewidth a little larger to see properly the colormap variation
        line = ax.add_collection3d(lc,zs=(Y[j,1:]+Y[j,:-1])/2, zdir='y') # add line to axes
        ax.invert_xaxis()
        
    fig.colorbar(lc,shrink=0.5, aspect=10,pad = 0.10)
    
    
    
def Frequencyplot(rawspace):
    
   data_new=rawspace
   # data_new= filter(data_new)
   win = 2 * sample_rate
   freqs, psd = signal.welch(data_new, sample_rate, nperseg=win)    
   return freqs, psd

def Waterplot_FFT(X,Y,Z,data_file_name):
    # Generate waterfall plot
    
    plt.rcParams.update(plt.rcParamsDefault)
    fig = plt.figure(figsize=(15,6))
    ax = fig.add_subplot(111, projection='3d')
    waterfall_plot(fig,ax,X,Y,Z) 
    ax.grid(False)
    
    ax.set_facecolor('white') 
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    
    # make the grid lines transparent
    ax.xaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    ax.yaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    ax.zaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    
    
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.tick_params(axis='both', which='minor', labelsize=14)
    
    
    ax.yaxis.offsetText.set_fontsize(15)
    ax.xaxis.offsetText.set_fontsize(15)
    
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%0.1f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%0.1f'))
    
   
    
    plt.xlabel('Frequency(Hz)',fontsize=15, labelpad=20)
    plt.ylabel('Time(sec)',fontsize=15, labelpad=20)
    ax.set_zlabel('Power',rotation=90,fontsize=15, labelpad=10)
    
    ax.set_xlim3d(np.max(X),np.min(X))
    ax.set_ylim3d(np.min(Y),np.max(Y))
    ax.set_zlim3d(np.min(Z),np.max(Z))
    
    
    plottitle=('Waterfall FFT plot')
    graphname='Waterfall_plot_'+str(data_file_name)+'.png'
    plt.savefig(os.path.join(path, graphname), bbox_inches='tight',dpi=200)
   
    plt.show()
    plt.clf()


def dataparsing_numpy(Data,time_o,data_file_name):
    
    rawspace =[]
    timestamp=0    
    time_window=[]   
    Data=np.array(Data)
    Data_len=Data.shape[0]
    
    print(Data_len)
   
    j=0
    
    
    for i in range(Data_len):
        
        timestamp=timestamp+time_o

        if j==0:
            time_window.append(time_o)
          
        else:
            time_window.append(timestamp)
        j=j+1
        print ("into the loop:", j)
        data_window=Data[i]
        freqs, psd = Frequencyplot(data_window)
        rawspace.append(psd)
            
    rawspace = np.array(rawspace)
    time_window = np.array(time_window)       
    
    x=freqs
    y=time_window
    X,Y = np.meshgrid(x,y)
    Z = rawspace  
    Waterplot_FFT(X,Y,Z,data_file_name)
    
    return rawspace,freqs,time_window


print(featurefile)

array_length = len(y)
time_o = y[array_length - 1]


print(featurefile)
tail=path_leaf(featurefile)
print(tail)
print(tail.split('.'))
A=tail.split('.')
data_file_name=A[0] 

rawspace,freqs,time_window=dataparsing_numpy(features_mat,time_o,data_file_name)





