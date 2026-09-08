import unittest



class MyTestCase(unittest.TestCase):
    def test_something(self):
        self.assertEqual(True, False)  # add assertion here


def getSomeActiveParticles():
    from Tools.Distributions_list import DummyTMBScm
    from particles import ParticleCrestClass
    from particles import ActiveParticlesClass
    import sys

    sys.path.append('../')
    from Tools import Distributions_list
    from Tools import Distributions

    distribution = DummyTMBScm(200, 500, 100)
    crest = ParticleCrestClass(1000, distribution=distribution, build=True)
    activeParticles = ActiveParticlesClass(1000)
    activeParticles << crest

    return activeParticles, crest, distribution


if __name__ == '__main__':
    unittest.main()
