import distribution_system as ds
TestStartingPositionAndVelocity = True

if TestStartingPositionAndVelocity:
    # prerequisites

    delka = 4
    sirka = 4
    vyska = 4


    from enum import Enum
    class Edge(Enum):
        UP = 1
        DOWN = 2
        LEFT = 3
        RIGHT = 4
        FRONT = 5
        BACK = 6

    import math
    import numpy as np
    class Hemisphere(Enum):
        UP = lambda x:  math.pi * (x + np.array([1 / 2, -1 / 2]))
        DOWN = lambda x: math.pi * (x - np.array([1 / 2, 1 / 2]))
        LEFT = lambda x: math.pi * (x - np.array([0, 1 / 2]))
        RIGHT = lambda x:  math.pi * (x - np.array([1, 1 / 2]))
        FRONT = lambda x: math.pi * x
        BACK = lambda x: math.pi * (x + np.array([1, 0]))


    def norm_spherical_to_cartesian(angle_packet: np.array):
        theta, phi = angle_packet[:, 0], angle_packet[:, 1]
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        return np.column_stack((x, y, z))

    def norm_spherical_to_cartesian_test(angle_packet: np.array):
        theta, phi = angle_packet[0,:,:], angle_packet[1,:,:]
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        return x,y,z

    test_particles = { "edge_index" : np.array([Edge.UP, Edge.DOWN, Edge.LEFT, Edge.RIGHT, Edge.FRONT, Edge.BACK]),
                       "particle_index": [Edge.UP, Edge.DOWN, Edge.LEFT, Edge.RIGHT, Edge.FRONT, Edge.BACK],
                        "velocity": np.random.rand(6, 2),  # úhly od 0 do 1
                        "position": np.zeros((6, 3)) }
    pos = np.zeros((6, 3))

    # lišíme se - hodnoty jsou v kódu náhodné

    xpos, ypos, zpos = np.zeros((6,1)), np.zeros((6,1)), np.zeros((6,1))
    # pozice na UP edgi tzn. pozice jsou tvaru [pos, +box size]

    X = 0
    Y = 1
    Z = 2

    # XY = UP, DOWN
    # YZ = LEFT, RIGHT
    # XZ = BACK, FRONT

    # pos = np.column_stack((np.zeros(particle_size)-delka/2, ypos))
    pos[:, X] = -delka / 2
    pos[:, Y] = ypos[:, 0]
    pos[:, Z] = zpos[:, 0]

    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.LEFT)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])
    # podmínka

    pos[:, X] = delka / 2
    pos[:, Y] = ypos[:, 0]
    pos[:, Z] = zpos[:, 0]
    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.RIGHT)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])

    pos[:, X] = xpos[:, 0]
    pos[:, Y] = sirka / 2
    pos[:, Z] = zpos[:, 0]
    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.BACK)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])

    pos[:, X] = xpos[:, 0]
    pos[:, Y] = -sirka / 2
    pos[:, Z] = zpos[:, 0]
    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.FRONT)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])

    pos[:, X] = xpos[:, 0]
    pos[:, Y] = ypos[:, 0]
    pos[:, Z] = vyska / 2
    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.UP)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])

    pos[:, X] = xpos[:, 0]
    pos[:, Y] = ypos[:, 0]
    pos[:, Z] = -vyska / 2
    test_particles["position"] = np.where((test_particles["edge_index"] == Edge.DOWN)[:, np.newaxis],
                                         pos,
                                         test_particles["position"])

    # rychlosti jsou dané úhlem a gridou

    for Edge_index, Hemisphere_index in zip([Edge.UP, Edge.DOWN, Edge.LEFT, Edge.RIGHT, Edge.FRONT, Edge.BACK],
                                            [Hemisphere.UP, Hemisphere.DOWN, Hemisphere.LEFT, Hemisphere.RIGHT,
                                             Hemisphere.FRONT, Hemisphere.BACK]):
        test_particles["velocity"] = np.where((test_particles["edge_index"] == Edge_index)[:, np.newaxis],
                                             Hemisphere_index(test_particles["velocity"]),
                                             test_particles["velocity"])

    # opět se lišíme v tom, že místo 1 je poč. rychlost 1
    test_particles["velocity"] = 1*norm_spherical_to_cartesian(test_particles["velocity"])

    # test

    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from mpl_toolkits.mplot3d import Axes3D

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    ax.xaxis._axinfo['grid'].update(color='gray', linestyle='-.', linewidth=0.5)
    ax.yaxis._axinfo['grid'].update(color='gray', linestyle='-.', linewidth=0.5)
    ax.zaxis._axinfo['grid'].update(color='gray', linestyle='-.', linewidth=0.5)

    for i, Hemi_index in zip(range(6),[Hemisphere.UP, Hemisphere.DOWN, Hemisphere.LEFT, Hemisphere.RIGHT,
                                             Hemisphere.FRONT, Hemisphere.BACK]):
        phi = np.linspace(0, 1, 100)
        theta = np.linspace(0, 1, 100)
        #phi, theta = np.mgrid[0:2*np.pi:10j, 0:np.pi:10j]
        angles = Hemi_index(np.column_stack((theta, phi)))
        theta, phi = angles[:,0], angles[:,1]
        theta_m, phi_m = np.meshgrid(theta, phi)
        k = 1
        x,y,z = norm_spherical_to_cartesian_test(np.array([theta_m,phi_m]))
        r = k*norm_spherical_to_cartesian(np.column_stack((theta, phi)))
        #x, y, z = r[:, 0], r[:, 1]
        from matplotlib import cm

        colors = ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD', '#8C564B', '#E377C2', '#7F7F7F', '#BCBD22', '#17BECF']
        ax.plot3D(test_particles["position"][i, 0], test_particles["position"][i, 1], test_particles["position"][i,2], "o", color=colors[i])
        ax.plot_wireframe(x+test_particles["position"][i,0],y+test_particles["position"][i,1],z+test_particles["position"][i,2],
                                       linewidth=1, antialiased=True, color=colors[i])
        #ax.plot_surface(x+test_particles["position"][i,X],y+test_particles["position"][i,Y],z+test_particles["position"][i,Z], cmap=cm.coolwarm,
        #               linewidth=0, antialiased=False)
    plt.show()