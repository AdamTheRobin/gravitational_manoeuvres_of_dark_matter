class DistributionClass:
    def __init__(self):
        self.params = {}
        self.N = None
        self.pdfMax = None
        self.pdfMin = None
        self.name = None
        self.fluxMax = None
        self.pdfFunction = None

    def setFluxMax(self, fMax):
        self.fluxMax = fMax
        return True

    def normaliseManual(self, number):
        self.N = number

    def pdfBoundaries(self, min, max):
        self.pdfMin = min
        self.pdfMax = max

    def generateFluxPDF(self, n):
        pass
