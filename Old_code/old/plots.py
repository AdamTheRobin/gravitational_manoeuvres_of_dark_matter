import matplotlib as mpl
import matplotlib.pyplot as plt
import math
import particle_plotter
import os
import scipy
import numpy as np

particles = load_all_particles(folder_path=folder_path)
particle_number = len(list(particles.keys()))
indexes = particles.keys()

if True:
    params = load_params(folder_path=folder_path)
else:
    params = {}
    params["particle_size"] = 1000

if type(particles) is not dict:
    print("Not dict")
    exit()

print("Celkem částic: ", particle_number)
j = 0
for i in particles.keys():
     if particles[i]["lifetime"] < 100:
        print("Start", particles[i]["lifetime"], particles[i]["position"], particles[i]["velocity"],np.linalg.norm(particles[i]["velocity"],axis=1))
        j += 1
print("Krátkých částic: ", j)

print(particles["1"]["position"][1,1])




#for i in indexes:
#    if math.fabs(particles[i]["delta_v"]) > 5000:
#        ax.plot(particles[i]["position"])

fiky = {"particle_color": plt.cm.hsv(np.linspace(0, 1, particle_number+1))}

# write histogram

if False:
    heat_map_data = []
    length = len(indexes)
    run_time = params["run"]["TIME"]
    cut = 10
    j = 0
    substituent = float('nan')
    for i in indexes:
        if j % cut == 0:
            print((j+1)/cut, "out of", length/cut)
            spawn_time = particles[i]["spawn_time"]
            death_time = spawn_time + len(particles[i]["position"])
            xy = particles[i]["position"][:,[0,1]]
            add = np.array(spawn_time*[[substituent, substituent]])
            whole_positions = xy
            if add.size != 0:
                whole_positions = np.append(add, whole_positions, axis=0)
            add = np.array((run_time-death_time)*[[substituent, substituent]])
            if add.size != 0:
                whole_positions = np.append(whole_positions, add, axis=0)
            heat_map_data.append(whole_positions)
        j += 1
    fig, ax = plt.subplots()
    heat_map_data = np.array(heat_map_data)
    heat_map_data=  heat_map_data.reshape((-1,2))
    delka, sirka, vyska = params["box_size"]
    h = ax.hist2d((heat_map_data[:,0])[~np.isnan(heat_map_data[:,0])],
                  heat_map_data[:,1][~np.isnan(heat_map_data[:,1])],
                  bins=[100,100], norm="log", cmap="inferno")
    fig.colorbar(h[3], ax=ax)

    plt.show()

if True:
    fig, ax = plt.subplots()
    random_p, edges_p, comp = count_particles(particles)

    if False:
        random_p = []
        edges_p = []

        p = []
        r = []
        for y in particles.keys():
            if int(y) < params["particle_size"]:
                if particles[y]["crossed_star"]:
                    p.append(particles[y]["delta_v"])
                else:
                    random_p.append(particles[y]["delta_v"])
            else:
                if particles[y]["crossed_star"]:
                    r.append(particles[y]["delta_v"])
                else:
                    edges_p.append(particles[y]["delta_v"])


    import statistics

    _, bins, _ = ax.hist([random_p, edges_p], bins=40, stacked=True, label=[f"Spawned random", "Spawned on edge", "Complex"], density=False)

    #mean = statistics.mean(z)
    #sd = statistics.stdev(z)
    #ax.plot(np.linspace(-150e3, 150e3, 10000), len(z) * scipy.stats.norm.pdf(np.linspace(-150e3, 150e3, 10000), mean, sd), )
    # plt.xlim([-150e3, 150e3])

    plt.savefig(folder_path + "/histogram.png")
    time = os.path.basename(os.path.normpath(folder_path))
    date = os.path.split(os.path.split(folder_path)[0])[1]
    plt.title("Histogram of delta_v values for " + date + " " + time)
    plt.gca().text(1.05, .95, f"Shortlived: {j} out of {particle_number}", ha='left', transform=plt.gca().transAxes)
    plt.gca().text(1.05, .90, f"Timestep: {params["step"]}", ha='left', transform=plt.gca().transAxes)
    if "step_count" in list(params.keys()):
        plt.gca().text(1.05, .85, f"Step count: {params["step_count"]}", ha='left', transform=plt.gca().transAxes)
    else :
        plt.gca().text(1.05, .85, f"Step count: {10000}", ha='left', transform=plt.gca().transAxes)
    plt.gca().text(1.05, .80, f"Complex count: {len(comp)}, {(len(comp)/(particle_number)):.1%}", ha='left', transform=plt.gca().transAxes)
    plt.subplots_adjust(right=0.65)
    data = []
    data.extend(edges_p)
    data.extend(random_p)

    import seaborn as sns
    def upper_rugplot(data, height=.05, ax=None, **kwargs):
        from matplotlib.collections import LineCollection
        ax = ax or plt.gca()
        kwargs.setdefault("linewidth", 1)
        segs = np.stack((np.c_[data, data],
                         np.c_[np.ones_like(data), np.ones_like(data) - height]),
                        axis=-1)
        lc = LineCollection(segs, transform=ax.get_xaxis_transform(), **kwargs)
        ax.add_collection(lc)

    upper_rugplot(edges_p)

    mean = np.nanmean(data)
    std = np.std(data, ddof=1, dtype=np.float64)
    std = std/len(data)-1

    print("Průměr, odchylka:", mean, std)
    edges_p = np.linspace(-5e5, 5e5, 100000)

    def gauss(x, mean= 0, std=1):
        return  1/(std * np.sqrt(2 * np.pi)) * np.exp( - (x - mean)**2 / (2 * std**2))

    # ax.plot(x, gauss(x,mean,std)*len(data), label="gauss")
    plt.legend(loc="best")
    plt.yscale("log")
    plt.xscale("linear")
    plt.show()

    print(params["run_length"])

delka, sirka, vyska = params["box_size"]

if True:
    fig, ax = plt.subplots()

    random_p = []
    edges_p = []

    p = []
    r = []
    comp = []
    comp_potential = []
    for y in particles.keys():
        if np.iscomplex(particles[y]["delta_v"]):
            # comp.append(np.imag(particles[y]["delta_v"]))
            real_part = np.real(particles[y]["delta_v"])
            imag_part = np.imag(particles[y]["delta_v"])
            comp.append((-imag_part**2)-params["initial_velocity"]**2)
        else:
            if int(y) < params["particle_size"]:
                random_p.append(((particles[y]["delta_v"] + params["initial_velocity"]) ** 2) - params["initial_velocity"] ** 2)
            else:
                edges_p.append(((particles[y]["delta_v"] + params["initial_velocity"]) ** 2) - params["initial_velocity"] ** 2)

    _, bins, _ = ax.hist([random_p, edges_p, comp], bins=200, stacked=True, label=[f"Spawned random", "Spawned on edge", "Complex"], density=False)
    plt.yscale("log")
    plt.show()

if False:
    podezrele = []
    for i in indexes:
        if math.fabs(particles[i]["delta_v"]) > 100:
            podezrele.append(i)

    i = 0
    if not os.path.isdir(folder_path + "/spec_particles"):
        os.mkdir(folder_path + "/spec_particles")

    # plot 3D plot of particles
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    edges_p = np.cos(u) * np.sin(v) * params["star_radius"]
    y = np.sin(u)*np.sin(v) * params["star_radius"]
    random_p = np.cos(v) * params["star_radius"]
    ax.plot_wireframe(edges_p, y, random_p, color="r")

    if params["track_trajectory"]:
        for i in indexes:
            if i in podezrele:

                ax.axes.set_xlim3d(left=-delka / 2, right=delka / 2)
                ax.axes.set_ylim3d(bottom=-sirka / 2, top=sirka / 2)
                ax.axes.set_zlim3d(bottom=-vyska / 2, top=vyska / 2)

                ax.plot(particles[i]["position"][:, 0], particles[i]["position"][:, 1], particles[i]["position"][:, 2], label=i, lw=2)
                ax.plot_wireframe(edges_p, y, random_p, color="r")
                plt.savefig(folder_path + "/spec_particles/particle3D-" + str(i).zfill(4) + ".png")
                plt.cla()



if False:
    if not os.path.isdir(folder_path + "/spec_particles_velocity_coloring"):
        os.makedirs(folder_path + "/spec_particles_velocity_coloring")
    number = len(podezrele)
    for i, j in zip(podezrele, range(len(podezrele))):
        print('\r', f"{j} out of {number}", end='')
        fig, ax = plt.subplots()
        pb = len(particles[i]["position"])
        c = plt.cm.viridis(np.linspace(0, 1, pb))
        t = np.linspace(0, 1, pb)
        diff = np.diff(particles[i]["position"],axis=0)
        diff = np.linalg.norm(diff, axis=1)
        l = ax.scatter(x=particles[i]["position"][:,0],y=particles[i]["position"][:,1], c=np.append(np.array(diff[0]), diff), edgecolor='none')
        fig.colorbar(l)
        if params["star_velocity"] == (0,0):
            circle1 = plt.Circle(
                params["initial_star_position"],
                params["star_radius"],
                color='r',
                fill=False)
            ax.add_patch(circle1)
        else:
            for a in range(pb):
                circle1 = plt.Circle(params["initial_star_position"]+params["step"]*particles[i]["spawn_time"]*params["star_velocity"],
                                     params["star_radius"],
                                     color='r',
                                     alpha = t[a],
                                     fill=False)
                ax.add_patch(circle1)
        plt.axis('scaled')
        plt.savefig(folder_path + "/spec_particles_velocity_coloring/particle" + i + ".png")
        #if particles[i]["spawn_time"] != 0:
        #    print("Nejsem random a jsem divný")
        plt.close()


if False:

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

if False:
    number = len(podezrele)
    for i, j in zip(podezrele, range(len(podezrele))):
        print('\r', f"{j} out of {number}", end='')
        fig, ax = plt.subplots()
        pb = len(particles[i]["position"])
        c = plt.cm.viridis(np.linspace(0, 1, pb))
        t = np.linspace(0, 1, pb)
        diff = np.diff(particles[i]["position"],axis=0)
        diff = np.linalg.norm(diff, axis=1)
        diff2 = np.diff(diff)
        # diff2 = np.append(diff2[0], diff2)
        # diff2 = np.append(diff2, diff2[-1])
        l = ax.scatter(x=particles[i]["position"][2:,0],y=particles[i]["position"][2:,1],
                       c=np.log10(diff2), edgecolor='none',
                       vmin=np.min(np.sign(diff2)*np.log10(np.abs(diff2))), vmax=np.max(np.sign(diff2)*np.log10(np.abs(diff2))))
        cbar = fig.colorbar(l)
        if params["star_velocity"] == (0,0):
            circle1 = plt.Circle(
                params["initial_star_position"],
                params["star_radius"],
                color='r',
                fill=False)
            ax.add_patch(circle1)
        else:
            for a in range(pb):
                circle1 = plt.Circle(params["initial_star_position"]+params["step"]*particles[i]["spawn_time"]*params["star_velocity"],
                                     params["star_radius"],
                                     color='r',
                                     alpha = t[a],
                                     fill=False)
                ax.add_patch(circle1)
        plt.axis('scaled')
        plt.savefig(folder_path + "/spec_particles_velocitydiff_coloring/particle" + i + ".png")
        #if particles[i]["spawn_time"] != 0:
        #    print("Nejsem random a jsem divný")
        plt.close()





