import numpy as np
import matplotlib.pyplot as plt
import os

file_path = r"D:\code\research\2Ddata\condon_1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860_solid36_ModeratelyObvious_SoftTissue_Absent_OvoidRound_NearSharp_NoLobulation_NoSpiculation_tSolid_uncertain_26.npy"
#sesuain lagisama directory file .npy yang ingin di load   
try:
    data = np.load(file_path)
    print(f"Data shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    print(f"Min: {data.min()}, Max: {data.max()}, Mean: {data.mean()}")

    # If it's a 2D image or has multiple channels, let's try to plot
    if len(data.shape) == 2:
        plt.imshow(data, cmap='gray')
        plt.colorbar()
        plt.title('X-ray Data')
        out_img = r'D:\code\research\sample_output.png' #ganti sesuai  directory yang diinginkan
        plt.savefig(out_img)
        print(f"Saved sample output to {out_img}")
    elif len(data.shape) == 3:
        # Just plot the first slice/channel
        plt.imshow(data[0], cmap='gray')
        plt.colorbar()
        plt.title('X-ray Data - Channel 0')
        out_img = r'D:\code\research\sample_output.png'
        plt.savefig(out_img)
        print(f"Saved sample output to {out_img}")
except Exception as e:
    print(f"Error loading or plotting data: {e}")
