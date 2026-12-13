import numpy as np

path = "artifacts/step01/lesson01_endings/B_accelerate_observations.npz"

with np.load(path) as data:
    observations = data["observations"]

print("数组形状：", observations.shape)

for t, obs in enumerate(observations):
    mask = obs[:, 0] > 0.5
    print(f"第 {t} 帧：有效实体数 = {mask.sum()}")
    print(obs[mask])
    print("无效槽位：")
    print(obs[~mask])