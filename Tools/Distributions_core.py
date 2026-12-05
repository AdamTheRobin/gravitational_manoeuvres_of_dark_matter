class DistributionClass:
    """Base class of the velocity distributions used for sampling the incoming flux."""

    def generateFluxPDF(self, n):
        """Return (acceptance probability, velocity vectors) for n trial particles."""
        raise NotImplementedError
