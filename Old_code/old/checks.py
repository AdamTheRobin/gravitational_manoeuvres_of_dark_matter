if False:
    plt.clf()
    fig, ax = plt.subplots()
    # plt.gca().set_aspect('equal')
    potential_check = {"position": np.arange(0.1, 5 * star["radius"], 5 * star["radius"] / 1000)}
    pos = potential_check["position"]
    print(pos)
    potential_check["position"] = np.column_stack((pos, np.zeros(len(potential_check["position"]))))
    acceleration = accelerator.acceleration(potential_check, star, "uniform_sphere_body")
    # extraticks = [star["radius"]]
    # plt.xticks(list(plt.xticks()[0]) + extraticks)
    ax.plot(pos, acceleration)
    acceleration = accelerator.acceleration(potential_check, star, "single_point")
    ax.plot(pos, acceleration)
    plt.savefig(str(directory) + "/pngs/potential_check.png")
    plt.show()
    plt.clf()