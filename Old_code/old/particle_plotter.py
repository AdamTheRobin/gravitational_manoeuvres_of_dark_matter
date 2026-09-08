import matplotlib.pyplot as plt
import accelerator as acc
import numpy as np
import matplotlib.patches as patches

def check_colorspace(colors, size):
    if not len(colors) >= size:
        return Warning


def show_particles(particles, star=False, velocity=False, force=False, show_box = None):
    check_colorspace(colors, len(particles["particle_index"]))
    fig, ax = plt.subplots()
    plt.gca().set_aspect('equal')
    c = [colors[c] for c in particles["particle_index"]]
    ax.scatter(particles["position"][:, 0],
               particles["position"][:, 1],
               c=c)
    if star is not False:
        circle1 = plt.Circle(star["position"],
                             star["radius"],
                             color='r',
                             fill=False)
        ax.add_patch(circle1)
    if velocity:
        ax.quiver(particles["position"][:, 0],
                  particles["position"][:, 1],
                  particles["velocity"][:, 0],
                  -particles["velocity"][:, 1])
    if force:
        acceleration = acc.acceleration(particles, star, body_type="uniform_sphere_body")
        ax.quiver(particles["position"][:, 0],
                  particles["position"][:, 1],
                  acceleration[:, 0],
                  -acceleration[:, 1],
                  color=c,
                  alpha=len(acceleration[:, 0]) * [0.5])
    if show_box is not None:
        x, y = show_box
        rect = patches.Rectangle((-x/2, -y/2), x, y, linewidth=1, edgecolor='r', facecolor='none')
        # Add the patch to the Axes
        ax.add_patch(rect)
    plt.show()
    return fig, ax, plt


def show_force(particles, star):
    check_colorspace(colors, len(particles["particle_index"]))
    fig, ax = plt.subplots()
    c = [colors[c] for c in particles["particle_index"]]
    ax.scatter(particles["position"][:, 0],
               particles["position"][:, 1],
               c=c)
    circle1 = plt.Circle(star["position"],
                         star["radius"],
                         color='r',
                         fill=False)
    ax.add_patch(circle1)
    acceleration = acc.acceleration(particles, star, body_type="uniform_sphere_body")
    ### Z NĚJAKÉHO DŮVODU JE TŘEBA MÍT PŘED ACCELERATION V 2. ARGUMENTU - PROTOŽE TO UKAZUJE BLBĚ
    ax.quiver(particles["position"][:, 0],
              particles["position"][:, 1],
              acceleration[:, 0],
              -acceleration[:, 1])
    plt.show()
    return


def plot_trajectories(all=False, *args):
    global particle_graveyard
    if not all:
        trajectories = []
        # condense_particles
        for index in args:
            trajectories.append(particle_graveyard[index]["position"])
        c = [colors[int(c)] for c in args]
        fig, ax = plt.subplots()
        for line, name in zip(trajectories, args):
            ax.plot(line[:, 0], line[:, 1], label=name)
        plt.show()
        return fig, ax
    elif all:
        trajectories = []
        # condense_particles
        for index in particle_graveyard.keys():
            trajectories.append(particle_graveyard[index]["position"])
        c = [colors[int(c)] for c in args]
        fig, ax = plt.subplots()
        for line, name in zip(trajectories, particle_graveyard.keys()):
            ax.plot(line[:, 0], line[:, 1], label=name)
        plt.show()
        return fig, ax, plt


def png_to_gif(directory):
    from PIL import Image
    import glob

    # Create the frames
    frames = []
    imgs = glob.glob("export/" + str(directory) + "/pngs/" + "*.png")
    for i in imgs:
        new_frame = Image.open(i)
        frames.append(new_frame)

    # Save into a GIF file that loops forever
    frames[0].save("export/" + str(directory) + '/png_to_gif.gif', format='GIF',
                   append_images=frames[1:],
                   save_all=True,
                   duration=60, loop=0)


def save_plot(particles, star, velocity, force, box, directory, fig_counter):
    c = [fiky["particle_color"][i] for i in particles["particle_index"]]
    fig, ax = plt.subplots()
    # plt.gca().set_aspect('equal')

    ax.scatter(particles["position"][:, 0],
               particles["position"][:, 1],
               c=c,
               s=0.1)
    if star is not False:
        circle1 = plt.Circle(star["position"],
                             star["radius"],
                             color='r',
                             fill=False)
        ax.add_patch(circle1)
    if velocity:
        ax.quiver(particles["position"][:, 0],
                  particles["position"][:, 1],
                  particles["velocity"][:, 0],
                  particles["velocity"][:, 1],
                  units='xy', scale=1)
    if force:
        acceleration = acc.acceleration(particles, star, body_type="uniform_sphere_body")
        ax.quiver(particles["position"][:, 0],
                  particles["position"][:, 1],
                  acceleration[:, 0],
                  acceleration[:, 1],
                  color=c,
                  alpha=len(acceleration[:, 0]) * [0.5],
                  units='xy', scale=1)
    if box:
        x, y = box
        rect = patches.Rectangle((-x / 2, -y / 2), x, y, linewidth=1, edgecolor='r', facecolor='none')
        # Add the patch to the Axes
        ax.add_patch(rect)

    plt.text(0.01, 1.10, "Out: " + str(np.max(particles["particle_index"]) - params["particle_size"]), ha='left',
             va='top', transform=ax.transAxes)
    plt.text(0.01, 1.05, "Star: " + str(star["position"]), ha='left', va='top',
             transform=ax.transAxes)
    # plt.xlim([-500, 500])
    # plt.ylim([-500, 500])
    plt.savefig("export/" + str(directory) + "/pngs/particles" + str(fig_counter).zfill(4) + ".png")
    plt.close()
    return True

"""
save_plot(particles=active_particles, star=star, velocity=True, force=True, box=params["box_size"],
          directory=current_date + "/" + current_time,
          fig_counter=fig_counter)
          
if t_ind == max_time - 1:
    save_plot(particles=active_particles, star=star, velocity=True, force=True, box=params["box_size"],
              directory=current_date + "/" + current_time,
              fig_counter=t_ind + 1)
    png_to_gif(current_date + "/" + current_time)

"""

def histogram():
    fig, ax = plt.subplots()
    z = []
    x = []
    for y in particle_export.keys():
        if int(y) < params["particle_size"]:
            if len(particle_export[y]["position"]) > 10 :
                z.append(particle_export[y]["delta_v"])
        else :
            if len(particle_export[y]["position"]) > 10:
                print(y)
                print(int(y))
                x.append(particle_export[y]["delta_v"])

    import statistics

    ax.hist([x, z], bins=100, stacked=True, label=["Edges", "Random"])
    mean = statistics.mean(z)
    sd = statistics.stdev(z)
    #ax.plot(np.linspace(-150e3, 150e3, 10000), len(z) * scipy.stats.norm.pdf(np.linspace(-150e3, 150e3, 10000), mean, sd), )
    plt.xlim([-150e3, 150e3])
    plt.legend(loc="best")
    plt.savefig("histogram.png")
    plt.show()