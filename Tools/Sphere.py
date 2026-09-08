import numpy as np

def UnitToCartesian(original):
    original = np.array(original)
    new = np.zeros((len(original), 3))
    new[:,0] = np.cos(original[:,0])
    new[:,1] = np.sin(original[:,0]) * np.cos(original[:,1])
    new[:,2] = np.sin(original[:,0]) * np.sin(original[:,1])
    return new

def toCartesian(original):  # nefunguje pro 1D
    original = np.array(original)
    new = np.zeros(np.shape(original))
    if original.ndim == 1:
        new[0] = original[0] * np.cos(original[1])
        new[1] = original[0] * np.sin(original[1]) * np.cos(original[2])
        new[2] = original[0] * np.sin(original[1]) * np.sin(original[2])
    elif original.ndim == 2:
        new[:, 0] = original[:, 0] * np.cos(original[:, 1])
        new[:, 1] = original[:, 0] * np.sin(original[:, 1]) * np.cos(original[:, 2])
        new[:, 2] = original[:, 0] * np.sin(original[:, 1]) * np.sin(original[:, 2])
    else:
        raise ValueError('Dimension mismatch')
    return new


def uniformlyCoveredSphere(n, r=1, spherical: bool = False) -> np.ndarray:
    # https://stackoverflow.com/questions/5408276/sampling-uniformly-distributed-random-points-inside-a-spherical-volume?fbclid=IwY2xjawF69BxleHRuA2FlbQIxMAABHSGjXKox_Fdx_6XkqGQaL7IQHoMA8ouJ5YJv7SvfMSz-TO6aTF7TtpZlHw_aem_0baf47Hkha2z1pBGYa6CpA
    new = np.random.rand(n, 3)
    #new[:, 0] = r * new[:,0]
    new[:, 0] = r * np.power(new[:, 0], 1 / 3)
    new[:, 1] = 1-2 * new[:, 1]
    new[:, 1] = np.arccos(new[:, 1])
    new[:, 2] = new[:, 2] * 2 * np.pi
    if not spherical:
        new = toCartesian(new)
    return new

def radialyCoveredSphere(n, r=1, spherical: bool = False) -> np.ndarray:
    # https://stackoverflow.com/questions/5408276/sampling-uniformly-distributed-random-points-inside-a-spherical-volume?fbclid=IwY2xjawF69BxleHRuA2FlbQIxMAABHSGjXKox_Fdx_6XkqGQaL7IQHoMA8ouJ5YJv7SvfMSz-TO6aTF7TtpZlHw_aem_0baf47Hkha2z1pBGYa6CpA
    new = np.random.rand(n, 3)
    #new[:, 0] = r * new[:,0]
    new[:,0] = r * new[:, 0]
    new[:, 1] = 1-2 * new[:, 1]
    new[:, 1] = np.arccos(new[:, 1])
    #new[:,1] = new[:,1]*np.pi
    new[:, 2] = new[:, 2] * 2 * np.pi
    if not spherical:
        new = toCartesian(new)
    return new

def toSpherical(xyz):
    spherical = np.zeros(xyz.shape)
    yz = xyz[:, 1] ** 2 + xyz[:, 2] ** 2
    spherical[:, 0] = np.sqrt(yz + xyz[:, 0] ** 2)
    spherical[:, 1] = np.arctan2(np.sqrt(yz), xyz[:, 0])  # for elevation angle defined from Z-axis down
    # ptsnew[:,4] = np.arctan2(xyz[:,2], np.sqrt(xy)) # for elevation angle defined from XY-plane up
    spherical[:, 2] = np.arctan2(xyz[:,1],xyz[:,2]) -1*(np.sign(np.arctan2(xyz[:,1],xyz[:,2]))-1)*np.pi
    return spherical


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(subplot_kw=dict(projection='3d'), layout='compressed')
    data = uniformlyCoveredSphere(1000, 1)
    ax.scatter(data[:,1],data[:,2],data[:,0],c='r')
    plt.show()
