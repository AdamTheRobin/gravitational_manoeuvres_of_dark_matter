from importlib.metadata import distribution

import numpy as np

from Distributions import *

if __name__ == '__main__':
    t = "two"
    match t:
        case "test":
            import matplotlib.pyplot as plt
            x = np.linspace(-50, 50, 10000)

            fig, ax = plt.subplots(layout='compressed')
            #distribution = StandardHaloDistribution(500, 200, 2)
            distribution = TestDistribution2()


            distribution.setFluxMax(1)
            #max_x = scipy.optimize.fmin(lambda xi: -distribution.pdfFlux(xi), 0)
            #print(max_x)
            #distribution.setFluxMax(distribution.pdfFlux(max_x))

            #ax.vlines(max_x, 0, 0.01)


            data_size = 1000000
            bin_num = 100
            data, probs = FullAcceptReject(distribution, data_size)
            #true_function = distribution.pdf(x)
            flux_function = distribution.pdfFlux(x)
            #norms = np.linalg.norm(data, axis=1)
            #plt.hist(np.linalg.norm(data, axis=1), bins=bin_num, weights=np.linalg.norm(data, axis=1),density=True))
            hist = np.histogram(data, bins=np.linspace(0,1,endpoint=True, num=bin_num), density=True)
            plt.hist(data, bins=np.linspace(-50,50,endpoint=True, num=bin_num),cumulative=False,density=True)
            #plt.xscale('log')
            #plt.yscale('log')
            plt.plot(x, flux_function)
            # plt.plot(x, flux_function)

            plt.show()
        case "two":
            sigma = 100
            v_max = 400
            V = 100
            distribution = DummyTMBScm(sigma, v_max, V)
            # max_x = scipy.optimize.fmin(lambda xi: -distribution.pdfFlux(xi), 0)
            distribution.fluxMax = 1
            data_size = 100000
            bin_num = 200

            print("GENERATING PARTICLES")
            data1, probs = FullAcceptReject(distribution.generatePDF, data_size, m=int(1e5))

            positions = distribution.assignPositionOnEdge(data1)




