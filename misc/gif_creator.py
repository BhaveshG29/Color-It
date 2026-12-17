from pathlib import Path
from PIL import Image

frames = [Image.open(p) for p in sorted(Path("val_imgs").glob("epoch_*.png"))]
frames[0].save("epochs.gif", save_all=True, append_images=frames[1:], duration=500, loop=0)
