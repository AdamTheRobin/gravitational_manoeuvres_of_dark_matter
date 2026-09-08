import load_data as ld

params, particles = ld.load_all()
import numpy as np

all_data = []
for key in particles.keys():
    all_data.append(particles[key]["position"])

print("Max_time:", params["run_length"])
# all_data = [[[1,1,1], [2,2,2], [3,3,3]], [[4,4,4], [6,6,6]], [[7,7,7], [8,8,8], [9,9,9]], [[5,5,5]]]

# generujeme dictionary v rozmezí datasetu
keys = list(particles.keys())
i=0
p_size = params["particle_size"]

# vygeneruje počet řádků v datasetu
fuse = p_size*[[]]
length = p_size*[0]
while i < p_size:
    keys = list(particles.keys())
    fuse[i] = particles[keys[i]]["position"]
    length[i] = len(fuse[i])
    i += 1

ran_coloring = np.array(length)

# spojujeme datasety
for index in list(particles.keys())[p_size:]:
    smallest_row = np.argmin(length)
    fuse[smallest_row] = np.append(fuse[smallest_row], particles[index]["position"],axis=0)
    length[smallest_row] = len(fuse[smallest_row])

# provedeme cut
print(np.max(length))
smallest_length = np.min(length)
for i in range(p_size):
    fuse[i] = fuse[i][0:smallest_length]

for i in range(p_size):
    print(len(fuse[i]))

max_key = int(list(particles.keys())[-1])
print(len(set(range(max_key))-set(particles.keys())))


# plot some
import matplotlib as mpl
import matplotlib.pyplot as plt
fig = plt.figure() # create the canvas for plottin

inch_to_centimetre = 1/2.54
inch_to_pt = 72
document_size_width = 363 # pt
width_to_height_ratio = 4/3
fig_height_pt = document_size_width/width_to_height_ratio
fig_width_pt = document_size_width

fig_width = fig_width_pt/inch_to_pt
fig_height = fig_height_pt/inch_to_pt


f, (ax1, ax2) = plt.subplots(1, 2, gridspec_kw={'width_ratios': [3, 1]},figsize=(16,9))
# a0 = plt.subplot(1,2,1)
ax1 = plt.subplot(1,2,1)
# (2,1,1) indicates total number of rows, columns, and figure number respectively
ax2 = plt.subplot(1,2,2)
data = np.array(fuse)
# cm = matplotlib.cm.get_cmap('RdYlBu')
plt.set_cmap("Spectral")
cmap = mpl.colormaps['Spectral']
colors = cmap(np.linspace(0, 1, 2000))
xlim, ylim, zlim = params["box_size"]
xlim, ylim, zlim = xlim/2, ylim/2, zlim/2
star_init = np.array(params["initial_star_position"])
star_vel = np.array(params["star_velocity"])
for i in range(smallest_length):
    if i % 10 == 0:
        ax1.set_xlim([-xlim, xlim])
        ax1.set_ylim([-ylim, ylim])
        ax2.set_xlim([-ylim, ylim])
        ax2.set_ylim([-ylim, ylim])
        ax1.scatter(data[:,i,0],data[:,i,1], c=colors[np.array(range(1000))+1000*np.where(ran_coloring>i, 1, 0)])
        ax2.tick_params(labelleft=False, length=0)
        star_position = star_init + i*params["step"]
        circle1 = plt.Circle(params["initial_star_position"]+params["step"]*i*star_vel,
                             params["star_radius"],
                             color='r',
                             fill=True,
                             alpha = 0.3)
        ax1.add_patch(circle1)
        ax2.scatter(data[:,i,2],data[:,i,1], c=colors[np.array(range(1000))+1000*np.where(ran_coloring>i, 1, 0)])
        #plt.text(0.01, 1.05, "Star: " + str(star_position[0]), ha='left', va='top',
        #         transform=ax.transAxes)
        #plt.rcParams["figure.figsize"] = [16/9, 9/9]
        plt.savefig("pokusy/brmbrmbrm6/brmbrmbrm" + str(i).zfill(5) + ".png",bbox_inches='tight')
        ax1.cla()
        ax2.cla()

