import numpy as np
import matplotlib.pyplot as plt
data = np.load("/home/nannan/DiffusionDrive/kmeans_navsim_traj_20.npy")
plt.figure(figsize=(8, 6))
for traj in data:
    plt.plot(traj[:, 0], traj[:, 1], marker='o', ms=3)
plt.xlabel('X'), plt.ylabel('Y'), plt.title('20-Trajectories'), plt.grid(alpha=0.3)
plt.show()
