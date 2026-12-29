import torch
import numpy as np

def cksaap_cv0():
    lines = []
    train = np.loadtxt('cifar_train/cksaapcv0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)

    return Embedding

ck_cv0= []
# LIST->NUMPY
ck_cv0= np.array(ck_cv0)
ck_cv0= cksaap_cv0()
ck_cv0= np.array(ck_cv0)
print(ck_cv0.shape[0])
print(ck_cv0.shape[1])


def CTDD_cv0():
    lines = []
    train = np.loadtxt('cifar_train/ctddcv0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

CT_cv0= []
# LIST->NUMPY
CT_cv0= np.array(CT_cv0)
CT_cv0= CTDD_cv0()
print(CT_cv0.shape[0])
print(CT_cv0.shape[1])

def blosum62_cv0():
    lines = []
    train = np.loadtxt('cifar_train/blosum62cv0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding


bl_cv0 = []
# LIST->NUMPY
bl_cv0= np.array(bl_cv0)
bl_cv0=  blosum62_cv0()

print(bl_cv0.shape[0])
print(bl_cv0.shape[1])

max_ck_cv0=np.amax(ck_cv0, axis=1)
max_ck_cv0 = max_ck_cv0.reshape(-1, 1)
min_ck_cv0=np.amin(ck_cv0, axis=1)
min_ck_cv0 = min_ck_cv0.reshape(-1, 1)
mean_ck_cv0=np.mean(ck_cv0, axis=1)
mean_ck_cv0 = mean_ck_cv0.reshape(-1, 1)
std_ck_cv0=np.std(ck_cv0, axis=1)
std_ck_cv0 = std_ck_cv0.reshape(-1, 1)
ck_cv0_ya=np.concatenate((max_ck_cv0,min_ck_cv0, mean_ck_cv0,std_ck_cv0),axis=1)

max_CT_cv0=np.amax(CT_cv0, axis=1)
max_CT_cv0 = max_CT_cv0.reshape(-1, 1)
min_CT_cv0=np.amin(CT_cv0, axis=1)
min_CT_cv0 = min_CT_cv0.reshape(-1, 1)
mean_CT_cv0=np.mean(CT_cv0, axis=1)
mean_CT_cv0 = mean_CT_cv0.reshape(-1, 1)
std_CT_cv0=np.std(CT_cv0, axis=1)
std_CT_cv0 = std_CT_cv0.reshape(-1, 1)
CT_cv0_ya=np.concatenate((max_CT_cv0,min_CT_cv0, mean_CT_cv0,std_CT_cv0),axis=1)

max_bl_cv0=np.amax(bl_cv0, axis=1)
max_bl_cv0 = max_bl_cv0.reshape(-1, 1)
min_bl_cv0=np.amin(bl_cv0, axis=1)
min_bl_cv0= min_bl_cv0.reshape(-1, 1)
mean_bl_cv0=np.mean(bl_cv0, axis=1)
mean_bl_cv0 = mean_bl_cv0.reshape(-1, 1)
std_bl_cv0=np.std(bl_cv0, axis=1)
std_bl_cv0 = std_bl_cv0.reshape(-1, 1)
bl_cv0_ya=np.concatenate((max_bl_cv0,min_bl_cv0, mean_bl_cv0,std_bl_cv0),axis=1)

ya_cv0=np.concatenate((ck_cv0_ya,CT_cv0_ya, bl_cv0_ya),axis=1)

def cksaap_ind0():
    lines = []
    train = np.loadtxt('cifar_test/cksaapind0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

ck_ind0= []
# LIST->NUMPY
ck_ind0= np.array(ck_ind0)
ck_ind0= cksaap_ind0()
ck_ind0= np.array(ck_ind0)
print(ck_ind0.shape[0])
print(ck_ind0.shape[1])

def CTDD_ind0():
    lines = []
    train = np.loadtxt('cifar_test/CTDDind0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

CT_ind0= []
# LIST->NUMPY
CT_ind0= np.array(CT_ind0)
CT_ind0= CTDD_ind0()
print(CT_ind0.shape[0])
print(CT_ind0.shape[1])

def blosum62_ind0():
    lines = []
    train = np.loadtxt('cifar_test/blosum62ind0.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

bl_ind0 = []
# LIST->NUMPY
bl_ind0= np.array(bl_ind0)
bl_ind0=  blosum62_ind0()

print(bl_ind0.shape[0])
print(bl_ind0.shape[1])

max_ck_ind0=np.amax(ck_ind0, axis=1)
max_ck_ind0 = max_ck_ind0.reshape(-1, 1)
min_ck_ind0=np.amin(ck_ind0, axis=1)
min_ck_ind0 = min_ck_ind0.reshape(-1, 1)
mean_ck_ind0=np.mean(ck_ind0, axis=1)
mean_ck_ind0 = mean_ck_ind0.reshape(-1, 1)
std_ck_ind0=np.std(ck_ind0, axis=1)
std_ck_ind0 = std_ck_ind0.reshape(-1, 1)
ck_ind0_ya=np.concatenate((max_ck_ind0,min_ck_ind0, mean_ck_ind0,std_ck_ind0),axis=1)

max_CT_ind0=np.amax(CT_ind0, axis=1)
max_CT_ind0 = max_CT_ind0.reshape(-1, 1)
min_CT_ind0=np.amin(CT_ind0, axis=1)
min_CT_ind0 = min_CT_ind0.reshape(-1, 1)
mean_CT_ind0=np.mean(CT_ind0, axis=1)
mean_CT_ind0 = mean_CT_ind0.reshape(-1, 1)
std_CT_ind0=np.std(CT_ind0, axis=1)
std_CT_ind0 = std_CT_ind0.reshape(-1, 1)
CT_ind0_ya=np.concatenate((max_CT_ind0,min_CT_ind0, mean_CT_ind0,std_CT_ind0),axis=1)

max_bl_ind0=np.amax(bl_ind0, axis=1)
max_bl_ind0 = max_bl_ind0.reshape(-1, 1)
min_bl_ind0=np.amin(bl_ind0, axis=1)
min_bl_ind0= min_bl_ind0.reshape(-1, 1)
mean_bl_ind0=np.mean(bl_ind0, axis=1)
mean_bl_ind0 = mean_bl_ind0.reshape(-1, 1)
std_bl_ind0=np.std(bl_ind0, axis=1)
std_bl_ind0 = std_bl_ind0.reshape(-1, 1)
bl_ind0_ya=np.concatenate((max_bl_ind0,min_bl_ind0, mean_bl_ind0,std_bl_ind0),axis=1)

ya_ind0=np.concatenate((ck_ind0_ya,CT_ind0_ya, bl_ind0_ya),axis=1)

np.random.seed(12)

test0= ya_ind0[np.random.choice(ya_ind0.shape[0], size=15010, replace=False), :]
print('shape:', test0.shape)
test_neg =test0[0:15010]

y_test_neg = [0 for _ in range(len(test_neg))]
test_neg= torch.Tensor(test_neg)

np.random.seed(12)
train0 = ya_cv0[np.random.choice(ya_cv0.shape[0], size=60101, replace=False), :]
print('shape:', train0.shape)
train_neg =train0[0:60101]
y_train_neg = [0 for _ in range(len(train_neg))]
train_neg= torch.Tensor(train_neg)
y_train_neg= torch.Tensor(y_train_neg)

neg = np.concatenate((train_neg, test_neg), axis=0)

import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib import rcParams
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import numpy as np

from sklearn.metrics.pairwise import euclidean_distances

rcParams['font.family'] = 'Times New Roman'

plt.rcParams['font.size'] = 5

from sklearn.neighbors import NearestNeighbors

k_values = np.arange(1, 10)
distances = []
for k in k_values:
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(neg)
    dist, _ = nn.kneighbors(neg)
    distances.append(dist[:, -1])

mean_dist = [np.mean(d) for d in distances]
mean_dist = np.array(mean_dist)
print('mean_dist')
print(mean_dist)

k=4
nn = NearestNeighbors(n_neighbors=k)
nn.fit(neg)
distances, indices = nn.kneighbors(neg)

threshold =0.12
core_samples = neg[distances[:, k-1] < threshold]

X_PIC=neg
X=core_samples

dbscan = DBSCAN(eps=0.6, min_samples=17)

dbscan_labels = dbscan.fit_predict(X)

silhouette = silhouette_score(X, dbscan_labels)
calinski = calinski_harabasz_score(X, dbscan_labels)
davies = davies_bouldin_score(X, dbscan_labels)
print(f"dbscan")
print(f"Silhouette Score: {silhouette}")
print(f"Calinski-Harabasz Score: {calinski}")
print(f"Davies-Bouldin Score: {davies}")

n_clusters = len(np.unique(dbscan_labels))
print("Number of clusters:", n_clusters)

centers = []
for label in np.unique(dbscan_labels):
    if label != -1:
        centers.append(np.mean(X[dbscan_labels == label], axis=0))

distances = euclidean_distances(X, centers)

sorted_indices = np.argsort(distances.ravel())

n_samples = 15605
selected_indices = []
for i in sorted_indices:
    index = i // distances.shape[1]
    if index not in selected_indices:
        selected_indices.append(index)
    if len(selected_indices) == n_samples:
        break

X_negative = X[selected_indices]

def cksaap_cv1():
    lines = []
    train = np.loadtxt('cifar_train/cksaapcv1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

ck_cv1= []
# LIST->NUMPY
ck_cv1 = np.array(ck_cv1)
ck_cv1= cksaap_cv1()
print(ck_cv1.shape[0])
print(ck_cv1.shape[1])

def CTDD_cv1():
    lines = []
    train = np.loadtxt('cifar_train/ctddcv1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

CT_cv1= []
# LIST->NUMPY
CT_cv1= np.array(CT_cv1)
CT_cv1= CTDD_cv1()
print(CT_cv1.shape[0])
print(CT_cv1.shape[1])

def blosum62_cv1():
    lines = []
    train = np.loadtxt('cifar_train/blosum62cv1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

bl_cv1 = []
# LIST->NUMPY

bl_cv1=  blosum62_cv1()
bl_cv1 = np.array(bl_cv1)
print(bl_cv1.shape[0])
print(bl_cv1.shape[1])

max_ck_cv1=np.amax(ck_cv1, axis=1)
max_ck_cv1 = max_ck_cv1.reshape(-1, 1)
min_ck_cv1=np.amin(ck_cv1, axis=1)
min_ck_cv1 = min_ck_cv1.reshape(-1, 1)
mean_ck_cv1=np.mean(ck_cv1, axis=1)
mean_ck_cv1 = mean_ck_cv1.reshape(-1, 1)
std_ck_cv1=np.std(ck_cv1, axis=1)
std_ck_cv1 = std_ck_cv1.reshape(-1, 1)
ck_cv1_ya=np.concatenate((max_ck_cv1,min_ck_cv1, mean_ck_cv1,std_ck_cv1),axis=1)

max_CT_cv1=np.amax(CT_cv1, axis=1)
max_CT_cv1 = max_CT_cv1.reshape(-1, 1)
min_CT_cv1=np.amin(CT_cv1, axis=1)
min_CT_cv1 = min_CT_cv1.reshape(-1, 1)
mean_CT_cv1=np.mean(CT_cv1, axis=1)
mean_CT_cv1 = mean_CT_cv1.reshape(-1, 1)
std_CT_cv1=np.std(CT_cv1, axis=1)
std_CT_cv1 = std_CT_cv1.reshape(-1, 1)
CT_cv1_ya=np.concatenate((max_CT_cv1,min_CT_cv1, mean_CT_cv1,std_CT_cv1),axis=1)

max_bl_cv1=np.amax(bl_cv1, axis=1)
max_bl_cv1 = max_bl_cv1.reshape(-1, 1)
min_bl_cv1=np.amin(bl_cv1, axis=1)
min_bl_cv1= min_bl_cv1.reshape(-1, 1)
mean_bl_cv1=np.mean(bl_cv1, axis=1)
mean_bl_cv1 = mean_bl_cv1.reshape(-1, 1)
std_bl_cv1=np.std(bl_cv1, axis=1)
std_bl_cv1 = std_bl_cv1.reshape(-1, 1)
bl_cv1_ya=np.concatenate((max_bl_cv1,min_bl_cv1, mean_bl_cv1,std_bl_cv1),axis=1)

ya_cv1=np.concatenate((ck_cv1_ya,CT_cv1_ya, bl_cv1_ya),axis=1)

np.random.seed(12)
train1 = ya_cv1[np.random.choice(ya_cv1.shape[0], size=12262, replace=False), :]
print('shape:', train1.shape)
train_pos =train1[0:12262]
y_train_pos = [1 for _ in range(len(train_pos))]
train_pos= torch.Tensor(train_pos)
y_train_pos= torch.Tensor(y_train_pos)

def cksaap_ind1():
    lines = []
    train = np.loadtxt('cifar_test/cksaapind1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

ck_ind1= []
# LIST->NUMPY
ck_ind1= np.array(ck_ind1)
ck_ind1= cksaap_ind1()
ck_ind1= np.array(ck_ind1)
print(ck_ind1.shape[0])
print(ck_ind1.shape[1])

def CTDD_ind1():
    lines = []
    train = np.loadtxt('cifar_test/CTDDind1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

CT_ind1= []
# LIST->NUMPY
CT_ind1= np.array(CT_ind1)
CT_ind1= CTDD_ind1()
print(CT_ind1.shape[0])
print(CT_ind1.shape[1])

def blosum62_ind1():
    lines = []
    train = np.loadtxt('cifar_test/blosum62ind1.txt', dtype=str, delimiter='	')
    train = train[:, 1:]
    Embedding = train.astype(np.float32)
    return Embedding

bl_ind1 = []
# LIST->NUMPY
bl_ind1= np.array(bl_ind1)
bl_ind1=  blosum62_ind1()

print(bl_ind1.shape[0])
print(bl_ind1.shape[1])

max_ck_ind1=np.amax(ck_ind1, axis=1)
max_ck_ind1 = max_ck_ind1.reshape(-1, 1)
min_ck_ind1=np.amin(ck_ind1, axis=1)
min_ck_ind1 = min_ck_ind1.reshape(-1, 1)
mean_ck_ind1=np.mean(ck_ind1, axis=1)
mean_ck_ind1 = mean_ck_ind1.reshape(-1, 1)
std_ck_ind1=np.std(ck_ind1, axis=1)
std_ck_ind1 = std_ck_ind1.reshape(-1, 1)
ck_ind1_ya=np.concatenate((max_ck_ind1,min_ck_ind1, mean_ck_ind1,std_ck_ind1),axis=1)

max_CT_ind1=np.amax(CT_ind1, axis=1)
max_CT_ind1 = max_CT_ind1.reshape(-1, 1)
min_CT_ind1=np.amin(CT_ind1, axis=1)
min_CT_ind1 = min_CT_ind1.reshape(-1, 1)
mean_CT_ind1=np.mean(CT_ind1, axis=1)
mean_CT_ind1 = mean_CT_ind1.reshape(-1, 1)
std_CT_ind1=np.std(CT_ind1, axis=1)
std_CT_ind1 = std_CT_ind1.reshape(-1, 1)
CT_ind1_ya=np.concatenate((max_CT_ind1,min_CT_ind1, mean_CT_ind1,std_CT_ind1),axis=1)

max_bl_ind1=np.amax(bl_ind1, axis=1)
max_bl_ind1 = max_bl_ind1.reshape(-1, 1)
min_bl_ind1=np.amin(bl_ind1, axis=1)
min_bl_ind1= min_bl_ind1.reshape(-1, 1)
mean_bl_ind1=np.mean(bl_ind1, axis=1)
mean_bl_ind1 = mean_bl_ind1.reshape(-1, 1)
std_bl_ind1=np.std(bl_ind1, axis=1)
std_bl_ind1 = std_bl_ind1.reshape(-1, 1)
bl_ind1_ya=np.concatenate((max_bl_ind1,min_bl_ind1, mean_bl_ind1,std_bl_ind1),axis=1)

ya_ind1=np.concatenate((ck_ind1_ya,CT_ind1_ya, bl_ind1_ya),axis=1)

np.random.seed(12)
test1 = ya_ind1[np.random.choice(ya_ind1.shape[0], size=3343, replace=False), :]
print('shape:', test1.shape)
test_pos =test1[0:3343]
y_test_pos = [1 for _ in range(len(test_pos))]
test_pos= torch.Tensor(test_pos)

pos = np.concatenate((train_pos, test_pos), axis=0)

from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score
X = np.concatenate((pos, X_negative), axis=0)
y = np.concatenate((np.ones(len(pos)), np.zeros(len(X_negative))), axis=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

y_pred_proba = rf.predict_proba(X_test)
threshold = 0.39
y_pred = (y_pred_proba[:, 1] >= threshold).astype(int)

conf_matrix = confusion_matrix(y_test, y_pred)

TN = conf_matrix[0, 0]
FP = conf_matrix[0, 1]
FN = conf_matrix[1, 0]
TP = conf_matrix[1, 1]

accuracy = (TP + TN) / (TP + TN + FP + FN)
sensitivity = TP / (TP + FN)
specificity = TN / (TN + FP)
mcc = (TP * TN - FP * FN) / ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5

print("Accuracy:", accuracy)
print("Sensitivity:", sensitivity)
print("Specificity:", specificity)
print("MCC:", mcc)



