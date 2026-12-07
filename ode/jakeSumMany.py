import numpy as np
import os
from OdePathTracer import OdePathTracer

opt = OdePathTracer("/home/exouser/labfetch/data/cali1mounthaug25.zarr","/home/exouser/pmdata/hourly_88101_2025.csv")
folder_name = "jakeSums"
indices = [43,44,50,122,29,25,68,73,60,72,51,69,34,48,94,17]

for idx in indices:
    sta_x = opt.x_idx[idx]
    sta_y = opt.y_idx[idx]
    aqis_id = opt.aqis_id[idx]
    point = [sta_x*3, sta_y*3] 
    frpcumsum = opt.jakeSum(startingPoint=point)
    file_name = "frpcumsum" + str(idx) + ".npy"
    file_path = os.path.join(folder_name, file_name)
    if frpcumsum.size != 0:
        np.save(file_path, frpcumsum)
        print(f"File Saved for index: {idx}")
    else:
        print("list empty")