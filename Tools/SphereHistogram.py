from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib as mpl
# from Colormaps.parula import *
import numpy as np
from Sphere import *
import sys

sys.path.append('../Tools')



class Rotation:
    def __init__(self):
        pass

    def rotation_matrix_z(self, angle):
        return np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])

    def rotation_matrix_y(self, angle):
        return np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])

    def rotation_matrix_x(self, angle):
        return np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])

    def rotate_z(self, vector, angle):
        return np.matmul(vector, self.rotation_matrix_z(angle))

    def rotate_y(self, vector, angle):
        return np.matmul(vector, self.rotation_matrix_y(angle))

    def rotate_x(self, vector, angle):
        return np.matmul(vector, self.rotation_matrix_x(angle))


# v = rot.rotate(vector=v,angle=p)

class Pyramid:
    def __init__(self):
        self.rotation = Rotation()
        pass

    def create_points(self, d, r=1):
        off = 0
        v0 = [0, 0, off]
        c = d
        v1 = [c, c, -r + off]
        v2 = [-c, c, -r + off]
        v3 = [c, -c, -r + off]
        v4 = [-c, -c, -r + off]
        return v0, v1, v2, v3, v4

    def create_squished(self, r, theta, phi, dtheta, dphi):
        v0 = [0, 0, 0]
        """ dphi = dphi/2
        dtheta = dtheta/2 """
        v1 = toCartesian([r, theta + dtheta, phi + dphi])
        v2 = toCartesian([r, theta - dtheta, phi + dphi])
        v3 = toCartesian([r, theta + dtheta, phi - dphi])
        v4 = toCartesian([r, theta - dtheta, phi - dphi])
        return v0, v1, v2, v3, v4

    def create_verts(self, d=1, r=1, angle_phi=0, angle_theta=0, dphi=1, dtheta=1):
        v0, v1, v2, v3, v4 = self.create_points(d, r)
        vecs = [v0, v1, v2, v3, v4]
        vecs = self.rotation.rotate_x(vecs, angle_theta)
        vecs = self.rotation.rotate_y(vecs, angle_phi)
        # vecs = self.rotation.rotate_z(vecs,angle_phi)
        v0 = vecs[0, :]
        v1 = vecs[1, :] * np.array([1, np.cos(angle_theta + dphi), np.cos(angle_theta + dphi)])
        v2 = vecs[2, :] * np.array([1, np.cos(angle_theta + dphi), np.cos(angle_theta + dphi)])
        v3 = vecs[3, :] * np.array([1, np.cos(angle_theta - dphi), np.cos(angle_theta - dphi)])
        v4 = vecs[4, :] * np.array([1, np.cos(angle_theta - dphi), np.cos(angle_theta - dphi)])

        """ v1 = vecs[1,:]
        v2 = vecs[2,:]
        v3 = vecs[3,:] 
        v4 = vecs[4,:]  """
        # print([v0,v1,v2,v3,v4])
        verts = [[v4, v3, v0], [v4, v2, v0], [v1, v2, v0], [v3, v1, v0], [v1, v2, v4, v3]]
        return verts

    def create_squished_verts(self, r, theta, phi, dtheta, dphi):
        v0, v1, v2, v3, v4 = self.create_squished(r, theta, phi, dtheta, dphi)
        # print([v0,v1,v2,v3,v4])
        verts = [[v4, v3, v0], [v4, v2, v0], [v1, v2, v0], [v3, v1, v0], [v1, v2, v4, v3]]
        return verts


# generate list of sides' polygons of our pyramid
# verts = [ [v[0],v[1],v[4]], [v[0],v[3],v[4]],
# [v[2],v[1],v[4]], [v[2],v[3],v[4]], [v[0],v[1],v[2],v[3]]]
def Identity(x):
    return x


def sphericalHistogram(sphericalData: np.ndarray, theta_number: int = 4, phi_number: int = 4, func = Identity,
                       weighting=False, sizeNormalize = False, maxIsOne = False):
    # vectors in form (r,θ,φ)

    #fig, ax = plt.subplots(subplot_kw={'projection': '3d'},
    #                       gridspec_kw=dict(top=1.07, bottom=0.02, left=0, right=1))
    fig, ax = plt.subplots(subplot_kw=dict(projection='3d'),layout='compressed')
    pyramid = Pyramid()
    cmap = mpl.colormaps['Spectral']
    theta = np.linspace(0,  np.pi, theta_number + 1)
    phi = np.linspace(0, 2 * np.pi, phi_number + 1)
    dphi = 2 * np.pi / phi_number / 2
    dtheta = np.pi / theta_number / 2



    if weighting:
        hist, edges_theta, edges_phi = np.histogram2d(sphericalData[:, 1], sphericalData[:, 2], bins=[theta, phi],
                                                      weights=sphericalData[:, 0], density=True)
    else:
        hist, edges_theta, edges_phi = np.histogram2d(sphericalData[:, 1], sphericalData[:, 2], bins=[theta, phi],
                                                      density=True)


    if sizeNormalize:
        hist = hist * theta_number * phi_number

    import matplotlib.colors as colors

    if maxIsOne:
        hist = hist/np.max(hist)

    norm = colors.Normalize(vmin=np.min(func(hist)), vmax=np.max(func(hist)))

    from matplotlib.colors import LightSource
    #ls = LightSource(270, 45)
    # rgb = ls.shade(z, cmap=cmap, vert_exag=0.1, blend_mode='soft')

    cosi_cosi = []
    cosi = []

    for j in range(theta_number):
        theta1 = theta[j]
        theta2 = theta[j + 1]
        theta_center = (theta1 + theta2) / 2
        for i in range(phi_number):
            phi1 = phi[i]
            phi2 = phi[i + 1]
            phi_center = (phi1 + phi2) / 2
            verts = pyramid.create_squished_verts(func(hist[j, i]),
                                                  theta=theta_center, phi=phi_center,
                                                  dphi=dphi, dtheta=dtheta)

            cosi.append(verts)
            ax.add_collection3d(Poly3DCollection(verts,
                                                 linewidths=0.3, edgecolors="black", alpha=1,
                                                 facecolors=cmap(norm(func(hist[j, i]))),zsort="min"))
            cosi_cosi.append(Poly3DCollection(verts,
                                                 linewidths=0.3, edgecolors="black", alpha=1,
                                                 facecolors=cmap(norm(func(hist[j, i])))))

    ax.view_init(elev=30, azim=200, roll=0)
    plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)

    # First remove fill
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # Now set color to white (or whatever is "invisible")
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Bonus: To get rid of the grid as well:
    ax.grid(False)

    #thetas_centers = (edges_theta[:-1]+edges_theta[1:])/2
    #phis_centers = (edges_phi[:-1]+edges_phi[1:])/2
    #u = np.broadcast_to(phis_centers, (50,50))
    #v = np.broadcast_to(thetas_centers.T, (50,50))
    #print(u)
    #mhist = func(hist)
    #z = (1+hist)*np.cos(u)* np.sin(v)*5
    #y = (1+hist)*np.sin(u)* np.sin(v)*5
    #x = (1+hist)*np.cos(v)*5
    #print(z)
    #ax.plot_wireframe(x, y, z, color="blue")
    #x, y, z = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 0]])
    #u, v, w = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 5]])
    #ax.quiver(x, y, z, u, v, w, arrow_length_ratio=0.1, color="black")
    #ax.set_axis_off()
    #fig.subplots_adjust(top=1.1, bottom=-.1)

    return fig, ax, hist, cosi_cosi, cosi

def sphericalBlob(sphericalData: np.ndarray, theta_number: int = 4, phi_number: int = 4, func = Identity,
                       weighting=False, sizeNormalize = False, maxIsOne = False):
    # vectors in form (r,θ,φ)

    #fig, ax = plt.subplots(subplot_kw={'projection': '3d'},
    #                       gridspec_kw=dict(top=1.07, bottom=0.02, left=0, right=1))
    fig, ax = plt.subplots(subplot_kw=dict(projection='3d'),layout='compressed')
    pyramid = Pyramid()
    cmap = mpl.colormaps['Spectral']
    theta = np.linspace(0,  np.pi, theta_number + 1)
    phi = np.linspace(0, 2 * np.pi, phi_number + 1)
    dphi = 2 * np.pi / phi_number / 2
    dtheta = np.pi / theta_number / 2

    if weighting:
        hist, edges_theta, edges_phi = np.histogram2d(sphericalData[:, 1], sphericalData[:, 2], bins=[theta, phi],
                                                      weights=sphericalData[:, 0], density=True)
    else:
        hist, edges_theta, edges_phi = np.histogram2d(sphericalData[:, 1], sphericalData[:, 2], bins=[theta, phi],
                                                      density=True)


    if sizeNormalize:
        hist = hist * theta_number * phi_number

    import matplotlib.colors as colors

    if maxIsOne:
        hist = hist/np.max(hist)

    norm = colors.Normalize(vmin=np.min(func(hist)), vmax=np.max(func(hist)))

    from matplotlib.colors import LightSource
    #ls = LightSource(270, 45)
    # rgb = ls.shade(z, cmap=cmap, vert_exag=0.1, blend_mode='soft')


    thetas_centers = (edges_theta[:-1] + edges_theta[1:]) / 2
    phis_centers = (edges_phi[:-1] + edges_phi[1:]) / 2
    thetas_centers = np.append(thetas_centers, np.pi)
    thetas_centers = np.append(0, thetas_centers)
    phis_centers = np.append(phis_centers, 2 * np.pi)
    phis_centers = np.append(0, phis_centers)
    # phis_centers = np.append(phis_centers, phis_centers[0:3])
    print(phis_centers.shape)
    print(thetas_centers.shape)

    # hist = np.column_stack((hist, hist))
    hist = np.row_stack((hist[-1, :], hist, hist[0, :]))
    hist = np.column_stack((hist[:, -1], hist, hist[:, 0]))


    import matplotlib.tri as mtri
    v,u = np.broadcast_arrays(thetas_centers, np.array([phis_centers]).T)
    U, V = u.ravel(), v.ravel()
    U = np.append(U, thetas_centers)
    V = np.append(V, phis_centers)
    triang = mtri.Triangulation(U, V)
    #v = np.transpose(v)
    # print(u)
    hist = np.transpose(hist)

    #plt.matshow(fitted_surf)

    """    z = (1 + hist) * np.cos(u) * np.sin(v)
    y = (1 + hist) * np.sin(u) * np.sin(v)
    x = (1 + hist) * np.cos(v)"""

    z = (1) * np.cos(u) * np.sin(v)
    y = (1) * np.sin(u) * np.sin(v)
    x = (1) * np.cos(v)

    x = x.ravel()
    y = y.ravel()
    z = z.ravel()

    U,V = u.flatten(), v.flatten()
    triang = mtri.Triangulation(U, V)



    min_radius = 2
    xmid = x[triang.triangles].mean(axis=1)
    ymid = y[triang.triangles].mean(axis=1)
    mask = xmid ** 2 + ymid ** 2 < min_radius ** 2
    triang.set_mask(mask)

    # Plot the surface.
    ax.plot_trisurf(x, y, z, triangles=triang.triangles, cmap=plt.cm.CMRmap)

    ax.view_init(elev=30, azim=200, roll=0)
    plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)

    # First remove fill
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # Now set color to white (or whatever is "invisible")
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Bonus: To get rid of the grid as well:
    ax.grid(False)


    #print(z)
    #ax.plot_wireframe(x, y, z, color="blue")
    x, y, z = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    u, v, w = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 3]])
    ax.quiver(x, y, z, u, v, w, arrow_length_ratio=0.1, color="black")
    ax.set_axis_off()
    #fig.subplots_adjust(top=1.1, bottom=-.1)

    return fig, ax


def sphericalBlobII(ax, sphericalData):
    import numpy as np
    from scipy.spatial import Delaunay
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d import Axes3D


    k = 30

    theta = np.linspace(0, np.pi, k + 1)
    phi = np.linspace(0, 2 * np.pi, k + 1)

    hist, edges_theta, edges_phi = np.histogram2d(sphericalData[:, 1], sphericalData[:, 2], bins=[theta, phi],
                                                  density=True)

    # domain parametrization

    thetas_centers = (edges_theta[:-1] + edges_theta[1:]) / 2
    phis_centers = (edges_phi[:-1] + edges_phi[1:]) / 2

    thetas_centers = np.append(thetas_centers, np.pi)
    thetas_centers = np.append(0, thetas_centers)
    phis_centers = np.append(phis_centers, 2*np.pi)
    phis_centers = np.append(0, phis_centers)
    # phis_centers = np.append(phis_centers, phis_centers[0:3])
    print(phis_centers.shape)
    print(thetas_centers.shape)

    # hist = np.column_stack((hist, hist))
    hist = np.row_stack((hist[-1,:], hist, hist[0,:]))
    hist = np.column_stack((hist[:,-1], hist, hist[:,0]))


    [X, Y] = np.meshgrid([thetas_centers], [phis_centers])
    hist = hist.T
    print(X.shape)
    print(Y.shape)
    print(hist.shape)
    hist = hist / np.max(hist)

    # sphere parametrization
    S3 = (1+hist)*np.cos(X) * np.sin(Y)
    S2 = (1+hist)*np.sin(X) * np.sin(Y)
    S1 = (1+hist)*np.cos(Y)

    # triangulate the points in [0,2pi] x [0,pi]
    tri = Delaunay(np.array([X.flatten(), Y.flatten()]).T)

    hist = hist + 1
    # plot the sphere
    ax.plot_trisurf(
        S3.flatten(), S2.flatten(), S1.flatten(), triangles=tri.simplices, cmap=plt.cm.CMRmap
    )

    ax.view_init(elev=30, azim=20, roll=0)
    return ax, hist

def sphere(ax, r=1):
    from mpl_toolkits.mplot3d import Axes3D
    import matplotlib.pyplot as plt
    import numpy as np

    # Make data
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = r * np.outer(np.cos(u), np.sin(v))
    y = r * np.outer(np.sin(u), np.sin(v))
    z = r * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, color='linen', alpha=0.5)

    return ax
    # Plot the surface
    """   

    # plot circular curves over the surface
    theta = np.linspace(0, 2 * np.pi, 100)
    z = np.zeros(100)
    x = r * np.sin(theta)
    y = r * np.cos(theta)

    ax.plot(x, y, z, color='black', alpha=0.75)
    ax.plot(z, x, y, color='black', alpha=0.75)

    ## add axis lines
    zeros = np.zeros(1000)
    line = np.linspace(-10, 10, 1000)

    ax.plot(line, zeros, zeros, color='black', alpha=0.75)
    ax.plot(zeros, line, zeros, color='black', alpha=0.75)
    ax.plot(zeros, zeros, line, color='black', alpha=0.75)"""


if __name__ == '__main__':
    data = np.random.rand(1000, 3)*2*np.pi
    from matplotlib import interactive
    interactive(True)

    #mpl.use('Qt5Agg')  # or can use 'TkAgg', whatever you have/prefer
    mpl.use('TkAgg')

    from Distributions import *
    sigma = 100
    v_max = 520
    V = 100
    distribution = DummyTMBScm(sigma, v_max, V)
    distribution.fluxMax = 1

    sphere_whatever, _ = FullAcceptReject(distribution.generatePDF, 1000000, 1000)
    data = toSpherical(sphere_whatever)
    # lalalala

    def my_func(x):
        return 1+x

    fig, ax, hist, cosi_cosi, cosi = sphericalHistogram(data, 25, 50, sizeNormalize=False, maxIsOne=True, func=my_func )

    #fig, ax = plt.subplots(subplot_kw=dict(projection='3d'), layout='compressed')
    #blob1, hist = sphericalBlobII(ax, data)
    #print(np.mean(hist))
    unitSphere = sphere(ax, 1+np.mean(hist))
    plt.show(block=True)

    with mpl.rc_context(rc={'interactive': False}):
        plt.show()

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import numpy as np
    import scipy.io


    def extract_poly3d_data(collections):
        """Extract vertices and faces from a list of Poly3DCollection objects."""
        all_vertices = []
        all_faces = []
        vertex_offset = 0

        for collection in collections:
            faces = collection.get_verts()  # List of faces
            vertices = set()
            for face in faces:
                for vertex in face:
                    vertices.add(tuple(vertex))

            vertices = list(vertices)
            vertex_indices = {vertex: i for i, vertex in enumerate(vertices)}

            # Convert faces to use vertex indices
            faces_indices = [[vertex_indices[tuple(vertex)] for vertex in face] for face in faces]

            all_vertices.extend(vertices)
            all_faces.extend(np.array(faces_indices) + vertex_offset)
            vertex_offset += len(vertices)

        return np.array(all_vertices), np.array(all_faces)


    # Extract data from your Poly3DCollection list
    #collections = cosi_cosi  # Replace with your list of Poly3DCollection objects
    #vertices, faces = extract_poly3d_data(collections)

    print(cosi)
    print(cosi_cosi)

    scipy.io.savemat("poly3d_data.mat", {"vertices": cosi, "faces": cosi_cosi})
