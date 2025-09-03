import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.special import expit  


data = pd.read_csv('ExperimentosG.csv')
features = data[['PEG', 'PEG%']]
target = data['PAMEDIO%']


def transform_target(y):
    y_scaled = np.clip(y/90, 1e-6, 1 - 1e-6) 
    return np.log(y_scaled/(1 - y_scaled))    

def inverse_transform(y_transformed):
    return 90 * expit(y_transformed)


target_transformed = transform_target(target)


model = Pipeline([
    ('scaler', StandardScaler()),  
    ('svr', SVR(kernel='rbf', C=1500, gamma='auto'))  
])


model.fit(features, target_transformed)


peg_range = np.linspace(data['PEG'].min(), data['PEG'].max(), 20)
peg_percent_range = np.linspace(data['PEG%'].min(), data['PEG%'].max(), 20)
X, Y = np.meshgrid(peg_range, peg_percent_range)
Z = np.zeros(X.shape)


for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        pred = model.predict([[X[i,j], Y[i,j]]])
        Z[i,j] = inverse_transform(pred)[0]
          

max_z = np.max(Z)
min_z = np.min(Z)
max_index = np.unravel_index(np.argmax(Z), Z.shape)
min_index = np.unravel_index(np.argmin(Z), Z.shape)
max_x, max_y = X[max_index], Y[max_index]
min_x, min_y = X[min_index], Y[min_index]
print(max_x,max_y,max_z)
print(min_x,min_y,min_z)


fig = plt.figure(figsize=(12,8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, label='Superfície SVR')
#ax.scatter(data['PEG'], data['PEG%'], data['PA2%'], 
 #          c='red', s=50, label='Dados PA2')
#ax.scatter(data['PEG'], data['PEG%'], data['PA%'], 
 #          c='blue', s=50, label='Dados PA')
ax.scatter(data['PEG'], data['PEG%'], data['PAMEDIO%'],  
           c='red', s=50, label='Dados PAMEDIO')
ax.scatter(max_x, max_y, max_z, c='gold', s=200, marker='*', label=f'Ponto de Máximo', depthshade=True)
#ax.scatter(min_x, min_y, min_z, c='darkblue', s=200, label=f'Ponto de Mínimo', depthshade=True)
ax.text(max_x, max_y, max_z, f'({max_x:.2f}, {max_y:.2f}, {max_z:.2f})', color='black')
#ax.text(min_x-100, min_y, min_z-5, f'({min_x:.2f}, {min_y:.2f}, {min_z:.2f})', color='black')

z_lim = ax.get_zlim()
y_lim = ax.get_ylim()
x_lim = ax.get_xlim()

# Linhas para o ponto de máximo
ax.plot([max_x, max_x], [max_y, max_y], [z_lim[0], max_z], color='orange', linestyle='-', lw=2)
ax.plot([max_x, max_x], [y_lim[0], max_y], [max_z, max_z], color='orange', linestyle='-', lw=2)
ax.plot([x_lim[0], max_x], [max_y, max_y], [max_z, max_z], color='orange', linestyle='-', lw=2)

# Linhas para o ponto de mínimo
#ax.plot([min_x, min_x], [min_y, min_y], [z_lim[0], min_z], color='cyan', linestyle='-', lw=2)
#ax.plot([min_x, min_x], [y_lim[0], min_y], [min_z, min_z], color='cyan', linestyle='-', lw=2)
#ax.plot([x_lim[0], min_x], [min_y, min_y], [min_z, min_z], color='cyan', linestyle='-', lw=2)


ax.set_xlabel('PEG', fontsize=12)
ax.set_ylabel('PEG%', fontsize=12)
ax.set_zlabel('PAMEDIO%', fontsize=12)
ax.set_title('Superfície SVR', fontsize=14)
ax.view_init(elev=0, azim=0)
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.legend()
plt.tight_layout()
plt.show()


predicted = inverse_transform(model.predict(features))  

plt.figure(figsize=(8,6))
plt.scatter(data['PAMEDIO%'], predicted, c='red', label='Dados PAMEDIO')
#plt.scatter(data['PA%'], predicted, c='blue', label='Dados PA')
#plt.scatter(data['PA2%'], predicted, c='red', label='Dados PA2')
plt.plot([0, 90], [0, 90], '--r', label='Linha Ideal', c = 'black')
plt.xlabel('Valores Reais', fontsize=12)
plt.ylabel('Valores Preditos', fontsize=12)
plt.title('Desempenho do SVR', fontsize=14)
plt.xlim(0, 90)
plt.ylim(0, 90)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()