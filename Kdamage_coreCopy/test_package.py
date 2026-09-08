import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from fontTools.misc.textTools import caselessSort
from numpy.linalg import norm
from constants import G

def tester_creation(s):
    match s.test_type:
        case "impact_parameter":
            s.crest.position = np.ones((s.size, 3))
            s.crest.position *= s.boxSize
            s.crest.velocity = np.zeros_like(s.crest.position)
            min_log = -np.log10(s.boxSize) - 5
            match s.test_dict[s.test_type]["scale"]:
                case "linear":
                    match s.test_dict[s.test_type]["slice"]:
                        case "diagonal":
                            s.crest.position[:, 0] = -s.crest.position[:, 0]
                            s.crest.position[:, 1] = -np.linspace(1, s.boxSize/s.radius, num=s.size) * s.radius
                            s.crest.position[:, 2] = -np.linspace(1, s.boxSize/s.radius, num=s.size) * s.radius
                            s.crest.velocity[:, 0] = np.ones(s.size) * s.distributionVelocity
                        case "on_down":
                            s.crest.position[:, 0] = -s.crest.position[:, 0]
                            s.crest.position[:, 1] = 0
                            s.crest.position[:, 2] = -np.linspace(1, s.boxSize/s.radius, num=s.size) * s.radius
                            s.crest.velocity[:, 0] = np.ones(s.size) * s.distributionVelocity
                        case "bottom":
                            s.crest.position[:, 0] = -np.linspace(1, s.boxSize/s.radius, num=s.size) * s.radius
                            s.crest.position[:, 1] = 0
                            s.crest.position[:, 2] = -s.crest.position[:, 2]
                            s.crest.velocity[:, 2] = np.ones(s.size) * s.distributionVelocity

                case "log":
                    match s.test_dict[s.test_type]["slice"]:
                        case "diagonal":
                            s.crest.position[:, 0] = -s.crest.position[:, 0]
                            s.crest.position[:, 1] = -np.logspace(min_log, 0, num=s.size, base=10) * s.boxSize
                            s.crest.position[:, 2] = -np.logspace(min_log, 0, num=s.size, base=10) * s.boxSize
                            s.crest.velocity[:, 0] = np.ones(s.size) * s.distributionVelocity
                        case "on_down":
                            s.crest.position[:, 0] = -s.crest.position[:, 0]
                            s.crest.position[:, 1] = 0
                            s.crest.position[:, 2] = -np.logspace(min_log, 0, num=s.size, base=10) * s.boxSize
                            s.crest.velocity[:, 0] = np.ones(s.size) * s.distributionVelocity
                        case "bottom":
                            s.crest.position[:, 0] = -np.logspace(min_log, 0, num=s.size, base=10) * s.boxSize
                            s.crest.position[:, 1] = 0
                            s.crest.position[:, 2] = -s.crest.position[:, 2]
                            s.crest.velocity[:, 2] = np.ones(s.size) * s.distributionVelocity

            if "plot_creation" in s.test_dict[s.test_type]["params"]:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

                from itertools import product, combinations
                a = s.boxSize
                r = [-a, a]
                points = np.array(list(product(r, r, r)))
                hrana_delka = 2 * a
                for idk, e in combinations(points, 2):
                    if np.isclose(np.linalg.norm(idk - e), hrana_delka):
                        ax.plot3D(*zip(idk, e), color="black", linewidth=2)

                ax.scatter(s.crest.position[:,0], s.crest.position[:,1],s.crest.position[:,2])
                plt.show()

        case "init_velocity_distribution":
            s.crest.generateParticles()
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(3,1)
            ax[0].hist(np.linalg.norm(s.crest.velocity[s.crest.face=="x+"], axis=1), bins=50, density=True)
            ax[1].hist(np.linalg.norm(s.crest.velocity[s.crest.face=="x-"], axis=1), bins=50, density=True)
            ax[2].hist(np.linalg.norm(s.crest.velocity[s.crest.face=="y+"], axis=1), bins=50, density=True)
            plt.show()


def tester_in_frame(s):
    match s.test_type:
        case "impact_parameter":
            match s.test_dict[s.test_type]["slice"]:
                case "on_down" | "bottom" | "diagonal":
                    if "plot_2D_in_trajectories" in s.test_dict[s.test_type]["params"]:
                        fig, ax = plt.subplots(figsize=(10, 10))
                        import hyperbola_plot
                        indexes = np.arange(s.size)[s.masks["influenced_crossers"]]
                        k = 20
                        indexes = indexes[-k:]

                        import matplotlib as mpl
                        cmap = mpl.colormaps['viridis']
                        barevne_indexy = np.linspace(0, 1, k)
                        colors = cmap(barevne_indexy)

                        mu = s.mass*G

                        left_branches, right_branches = hyperbola_plot.calculate_all_trajectories(
                            s.crest.position[indexes, :],
                            s.crest.velocity[indexes, :],
                            mu,
                            s.boxSize * np.sqrt(3),
                            num_points=100000)

                        _, end_branches = hyperbola_plot.calculate_all_trajectories(s.graveyard.position[indexes, :],
                                                                                    s.graveyard.velocity[indexes, :],
                                                                                    mu,
                                                                                    s.boxSize * np.sqrt(3),
                                                                                    num_points=100000)

                        import oscilator_plot
                        oscilator_branches = oscilator_plot.calculate_harmonic_oscillator_trajectory(s.test_dict["data"]["on_star"]["position"][-k:],
                                                                                                     s.test_dict["data"]["on_star"]["velocity"][-k:],
                                                                                                     s.test_dict["data"]["from_star"]["position"][-k:],
                                                                                                     s.mass,
                                                                                                     s.radius,
                                                                                                     G,
                                                                                                     num_points=10000)

                        for left, right, end, oscilator, c in zip(left_branches, right_branches, end_branches,
                                                                  oscilator_branches, colors):
                            left_mask_box = np.linalg.norm(left, axis=-1, ord=np.inf) <= s.boxSize
                            left_mask_star = np.linalg.norm(left, axis=-1) >= s.radius
                            left_mask = left_mask_box & left_mask_star

                            right_mask_box = np.linalg.norm(right, ord=np.inf, axis=-1) <= s.boxSize
                            right_mask_star = np.linalg.norm(right, axis=-1) >= s.radius
                            right_mask = right_mask_box & right_mask_star

                            end_mask_box = np.linalg.norm(right, ord=np.inf, axis=-1) <= s.boxSize
                            end_mask_star = np.linalg.norm(right, axis=-1) >= s.radius
                            end_mask = end_mask_box & end_mask_star

                            xl, yl, zl = left[left_mask, 0], left[left_mask, 1], left[left_mask, 2]
                            xr, yr, zr = right[right_mask, 0], right[right_mask, 1], right[right_mask, 2]
                            xe, ye, ze = end[end_mask, 0], end[end_mask, 1], end[end_mask, 2]
                            xo, yo, zo = oscilator[:, 0], oscilator[:, 1], oscilator[:, 2]

                            xi = np.append(left[~left_mask_star, 0], right[~right_mask_star, 0])
                            yi = np.append(left[~left_mask_star, 1], right[~right_mask_star, 1])
                            zi = np.append(left[~left_mask_star, 2], right[~right_mask_star, 2])

                            ax.plot(xl, zl, c=c)
                            ax.plot(xr, zr, c=c, alpha=0.5)
                            ax.plot(xe, ze, c=c)
                            ax.plot(xo, zo, c=c, alpha=0.5)
                            ax.plot(xi, zi, c=c, ls="--")

                        alpha = np.linspace(0,2*np.pi+0.01, 1000, )
                        rx = s.radius * np.cos(alpha)
                        ry = s.radius * np.sin(alpha)

                        ax.plot(rx, ry, c="orange")
                        ax.set_xlim(-3*s.radius, 3*s.radius)
                        ax.set_ylim(-2*s.radius, 2*s.radius)
                        """if "plot_creation" in s.test_dict[s.test_type]["params"]:
                            fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

                            from itertools import product, combinations
                            a = s.boxSize
                            r = [-a, a]
                            points = np.array(list(product(r, r, r)))
                            hrana_delka = 2 * a
                            for idk, e in combinations(points, 2):
                                if np.isclose(np.linalg.norm(idk - e), hrana_delka):
                                    ax.plot3D(*zip(idk, e), color="black", linewidth=2)

                            ax.scatter(s.crest.position[:, 0], s.crest.position[:, 1], s.crest.position[:, 2])
                            plt.show()
                        """
                    if "plot_3D_trajectories" in s.test_dict[s.test_type]["params"]:
                        import hyperbola_plot

                        k = s.size-1
                        indexes = np.arange(s.size)[-k:]
                        import matplotlib as mpl
                        cmap = mpl.colormaps['viridis']
                        barevne_indexy = np.linspace(0, 1, len(indexes))
                        colors = cmap(barevne_indexy)

                        mu = s.mass * G
                        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

                        from itertools import product, combinations
                        a = s.boxSize
                        r = [-a, a]
                        points = np.array(list(product(r, r, r)))
                        hrana_delka = 2 * a
                        for idk, e in combinations(points, 2):
                            if np.isclose(np.linalg.norm(idk - e), hrana_delka):
                                ax.plot3D(*zip(idk, e), color="black", linewidth=2)

                        left_branches, right_branches = hyperbola_plot.calculate_all_trajectories(
                            s.crest.position[indexes, :],
                            s.crest.velocity[indexes, :],
                            mu,
                            s.boxSize * np.sqrt(3),
                            num_points=100000)

                        _, end_branches = hyperbola_plot.calculate_all_trajectories(s.graveyard.position[indexes, :],
                                                                                    s.graveyard.velocity[indexes, :],
                                                                                    mu,
                                                                                    s.boxSize * np.sqrt(3),
                                                                                    num_points=100000)
                        ignore_oscilator = True
                        if ignore_oscilator:
                            oscilator_branches = [np.zeros((1, 3)) for _ in range(k)]
                        else:
                            import oscilator_plot
                            oscilator_branches = oscilator_plot.calculate_harmonic_oscillator_trajectory(
                                s.test_dict["data"]["on_star"]["position"][-k:],
                                s.test_dict["data"]["on_star"]["velocity"][-k:],
                                s.test_dict["data"]["from_star"]["position"][-k:],
                                s.mass,
                                s.radius,
                                G,
                                num_points=10000)


                        for left, right, end, oscilator, c in zip(left_branches, right_branches, end_branches,
                                                                  oscilator_branches, colors):
                            left_mask_box = np.linalg.norm(left, axis=-1, ord=np.inf) <= s.boxSize
                            left_mask_star = np.linalg.norm(left, axis=-1) >= s.radius
                            left_mask = left_mask_box & left_mask_star

                            right_mask_box = np.linalg.norm(right, ord=np.inf, axis=-1) <= s.boxSize
                            right_mask_star = np.linalg.norm(right, axis=-1) >= s.radius
                            right_mask = right_mask_box & right_mask_star

                            end_mask_box = np.linalg.norm(right, ord=np.inf, axis=-1) <= s.boxSize
                            end_mask_star = np.linalg.norm(right, axis=-1) >= s.radius
                            end_mask = end_mask_box & end_mask_star

                            xl, yl, zl = left[left_mask, 0], left[left_mask, 1], left[left_mask, 2]
                            xr, yr, zr = right[right_mask, 0], right[right_mask, 1], right[right_mask, 2]
                            xe, ye, ze = end[end_mask, 0], end[end_mask, 1], end[end_mask, 2]
                            if not ignore_oscilator:
                                xo, yo, zo = oscilator[:, 0], oscilator[:, 1], oscilator[:, 2]

                            xi = np.append(left[~left_mask_star, 0], right[~right_mask_star, 0])
                            yi = np.append(left[~left_mask_star, 1], right[~right_mask_star, 1])
                            zi = np.append(left[~left_mask_star, 2], right[~right_mask_star, 2])

                            ax.plot(xl, yl, zl, c=c)
                            #ax.plot(xr, yr, zr, c=c, alpha=0.5)
                            ax.plot(xe, ye, ze, c=c)
                            if not ignore_oscilator:
                                ax.plot(xo, yo, zo, c=c, alpha=0.5)
                            # ax.plot(xi, yi, zi, c=c, ls="--")

                        alpha = np.linspace(0, 2 * np.pi + 0.01, 1000, )
                        rx = s.radius * np.cos(alpha)
                        ry = s.radius * np.sin(alpha)
                        scale = "none"
                        if scale == "asinh":
                            ax.set_xscale("asinh")
                            ax.set_yscale("asinh")
                            ax.set_zscale("asinh")
                        elif scale == "symlog":
                            ax.set_xscale("symlog", linthresh=s.radius*10)
                            ax.set_yscale("symlog", linthresh=s.radius*10)
                            ax.set_zscale("symlog", linthresh=s.radius*10)
                        # ax.plot(rx, ry, c="orange")
                        ax.set_title(f"Pos. type: {s.test_dict[s.test_type]["slice"]}, v_f={int(s.distributionVelocity)} km/s")
                        ax.set_xlabel("X (boost) [km]")
                        ax.set_ylabel("Y [km]")
                        ax.set_zlabel("Z [km]")
                        plt.savefig(f"../simulation_results/impact_parameter/TRAJECTORY_{s.test_dict[s.test_type]["slice"]}_v{s.distributionVelocity}.png", dpi=600)
                        import pickle
                        with open(
                                f"../simulation_results/impact_parameter/TRAJECTORY_{s.test_dict[s.test_type]["slice"]}_v{s.distributionVelocity}.pkl",
                                'wb') as file:
                            pickle.dump(fig, file)

def tester_distribution(s):
    match s.test_type:
        case "impact_parameter":
            fig, ax = plt.subplots()
            match s.test_dict[s.test_type]["slice"]:
                case "on_down" | "diagonal":
                    impact_parameter = np.sqrt(s.crest.position[:,1]**2 +s.crest.position[:,2]**2)
                    velocity_change  = np.linalg.norm(s.graveyard.velocity, axis=-1)-np.linalg.norm(s.crest.velocity, axis=-1)
                    ax.plot(impact_parameter, velocity_change)
                    #ax.set_xscale("")
                case "bottom":
                    impact_parameter = np.abs(s.crest.position[:, 0])
                    velocity_change = np.linalg.norm(s.graveyard.velocity, axis=-1) - np.linalg.norm(s.crest.velocity, axis=-1)
                    fig, ax = plt.subplots()
                    ax.plot(impact_parameter, velocity_change)
                    #ax.set_xscale("log")
                    #ax.set_yscale("symlog", linthresh=1.)

            ax.set_xlim(0,s.boxSize*np.sqrt(3))
            ax.set_xlabel("Impact parameter [km]")
            ax.set_ylabel("Velocity change [km/s]")
            ax.set_title(f"Pos. type: {s.test_dict[s.test_type]["slice"]}, v_f={int(s.distributionVelocity)} km/s")
            plt.savefig(f"../simulation_results/impact_parameter/OUTV_{s.test_dict[s.test_type]["slice"]}_v{int(s.distributionVelocity)}.png")
            import pickle
            with open(f"../simulation_results/impact_parameter/OUTV_{s.test_dict[s.test_type]["slice"]}_v{int(s.distributionVelocity)}.pkl", 'wb') as file:
                pickle.dump(fig, file)

def tester(s, part):
    match part:
        case "creation":
            tester_creation(s)
        case "in_frame":
            tester_in_frame(s)
        case "distribution":
            tester_distribution(s)


def self_test(simulation):
    match simulation.test_type:
        case "impact_parameter":
            velocity_in = norm(simulation.crest.velocity, axis=-1)
            velocity_out = norm(simulation.graveyard.velocity, axis=-1)
            # print(np.max(np.where(np.isnan(velocity_out))[0]))
            impact_parameter = np.sqrt(simulation.crest.position[:, 1] ** 2 + simulation.crest.position[:, 2] ** 2)
            fig, ax = plt.subplots(2, 1)
            ax[0].scatter(impact_parameter[simulation.side["nabezna"]], velocity_out[simulation.side["nabezna"]])
            ax[1].scatter(impact_parameter[simulation.side["zabezna"]], velocity_out[simulation.side["zabezna"]])
            ax[0].set_xscale('log')
            ax[1].set_xscale('log')
            plt.show()
