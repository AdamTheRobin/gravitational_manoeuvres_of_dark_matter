def png_to_gif_custom():
    from PIL import Image
    import glob
    import tkinter
    from tkinter import filedialog

    tkinter.Tk().withdraw()  # prevents an empty tkinter window from appearing

    directory = filedialog.askdirectory()
    if not directory:
        print("Not folder")
        exit()

    # Create the frames
    frames = []
    imgs = glob.glob(directory + "/*.png")
    # print(len(imgs))
    for i in imgs:
        new_frame = Image.open(i)
        frames.append(new_frame)
    # frames = frames[::10]
    # Save into a GIF file that loops forever
    frames[0].save(directory +"/animation.gif", format='GIF',
                   append_images=frames[1::10],
                   save_all=True,
                   duration=60, loop=0)

    print("Gif created")

png_to_gif_custom()