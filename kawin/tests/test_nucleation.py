import numpy as np
from numpy.testing import assert_allclose
import pytest

from kawin.Constants import AVOGADROS_NUMBER, BOLTZMANN_CONSTANT
from kawin.precipitation import PrecipitateParameters, MatrixParameters, NucleationBarrierParameters, NucleationSiteParameters
from kawin.precipitation.NucleationRate import computeSteadyStateNucleation, nucleationBarrier, zeldovich

def test_nucleation_barrier_updating():
    '''
    tests that the nucleation barrier factors in precipitate parameters
    will automatically update with updated values
    '''
    prec = PrecipitateParameters('phase')
    
    with pytest.raises(ValueError):
        value = prec.nucleation.GBk

    prec.gamma = 0.3
    assert_allclose(prec.nucleation.GBk, 0.5, rtol=1e-3)

    types = ['bulk', 'dislocations', 'grain boundaries', 'grain edges', 'grain corners']
    # Order is [area factor, volume factor, gb removal, area removal]
    test_values = {
        'bulk': [12.566370614359172, 4.1887902047863905, 0.0, 1.0],
        'dislocations': [12.566370614359172, 4.1887902047863905, 0.0, 1.0],
        'grain boundaries': [6.283185307179586, 1.308996938995747, 2.356194490192345, 0.8660254037844386],
        'grain edges': [4.078042913449462, 0.6718303352064217, 2.0625519078301955, 0.8102657977661342],
        'grain corners': [2.975471716584403, 0.42215773311582705, 1.7089985172369215, 0.7375575391181026],
    }
    for t in types:
        prec.nucleation.setNucleationType(t)
        assert_allclose([prec.nucleation.areaFactor, prec.nucleation.volumeFactor, prec.nucleation.gbRemoval, prec.nucleation.areaRemoval], 
                        test_values[t], rtol=1e-3)
        
    # test if gamma is too small, then ValueError is raised for grain boundaries, edges, corners
    prec.gamma = 0.1
    for t in ['grain boundaries', 'grain edges', 'grain corners']:
        prec.nucleation.setNucleationType(t)
        with pytest.raises(ValueError):
            value = prec.nucleation.areaFactor

        with pytest.raises(ValueError):
            value = prec.nucleation.volumeFactor

        with pytest.raises(ValueError):
            value = prec.nucleation.gbRemoval

        with pytest.raises(ValueError):
            value = prec.nucleation.areaRemoval

    # assert that if gb nucleation, then setting shape to non-spherical will raise ValueError
    with pytest.raises(ValueError):
        prec.nucleation.setNucleationType('grain boundaries')
        prec.shapeFactor.setPrecipitateShape('plate')

    # assert that if non-spherical shape, then setting gb nucleation will raise ValueError
    prec.nucleation.setNucleationType('dislocations')
    prec.shapeFactor.setPrecipitateShape('sphere')
    with pytest.raises(ValueError):
        prec.shapeFactor.setPrecipitateShape('plate')
        prec.nucleation.setNucleationType('grain boundaries')
        

def test_nucleation_barrier_shape():
    '''
    test that shape of nucleation barrier factors are same length as GBk
    '''
    prec = PrecipitateParameters('phase')
    
    gbk = prec.nucleation.description.gbRatio(0.3, np.linspace(0.1, 0.2, 10))
    values = prec.nucleation.description.areaFactor(gbk)
    assert gbk.shape == values.shape

    values = prec.nucleation.description.volumeFactor(gbk)
    assert gbk.shape == values.shape

    values = prec.nucleation.description.gbRemoval(gbk)
    assert gbk.shape == values.shape

    values = prec.nucleation.description.areaRemoval(gbk)
    assert gbk.shape == values.shape

def test_nucleation_barrier_rcrit():
    '''
    test value of Rcrit and Gcrit
    '''
    prec = PrecipitateParameters('phase')
    prec.gamma = 0.2
    prec.nucleation.setNucleationType('grain boundaries')

    rcrit = prec.nucleation.Rcrit(10000)
    gcrit = prec.nucleation.Gcrit(10000, 3e-9)

    assert_allclose(rcrit, 3.9999e-5, rtol=1e-3)
    assert_allclose(gcrit, 1.9437632e-18, rtol=1e-3)

def test_nucleation_site_updating():
    '''
    test that updating volume and composition will update nucleation site parameters
    '''
    matrix = MatrixParameters('A')

    with pytest.raises(ValueError):
        value = matrix.nucleationSites.GBareaN0

    with pytest.raises(ValueError):
        value = matrix.nucleationSites.GBedgeN0

    # GB corner N0 does not depend on molar volume
    value = matrix.nucleationSites.GBcornerN0

    matrix.volume.setVolume(1e-5, 'VM', 4)
    assert_allclose(matrix.nucleationSites.VmAlpha, 1e-5, rtol=1e-3)
    
    matrix.initComposition = 1e-3
    assert_allclose(matrix.nucleationSites.bulkN0, 6.022e25, rtol=1e-3)

    # If bulkN0 is set, then don't update
    matrix.nucleationSites.bulkN0 =1e30
    matrix.initComposition = 2e-3
    assert_allclose(matrix.nucleationSites.bulkN0, 1e30, rtol=1e-3)

def _ellipsoidArea(shape, ar):
    '''
    Surface area of a spheroid with the volume of a unit sphere, by numerical integration
    '''
    # Semi-axis along the axis of rotation (c) and normal to it (a)
    a, c = (ar**(-1/3), ar**(2/3)) if shape == 'needle' else (ar**(1/3), ar**(-2/3))
    theta = np.linspace(0, np.pi, 20001)
    f = 2*np.pi*a*np.sin(theta) * np.sqrt((a*np.cos(theta))**2 + (c*np.sin(theta))**2)
    return np.sum((f[1:] + f[:-1]) / 2 * np.diff(theta))

@pytest.mark.parametrize('site, shape, ar', [
    ('bulk', 'sphere', 1),
    ('dislocations', 'needle', 1.5),
    ('bulk', 'needle', 5),
    ('bulk', 'plate', 5),
    ('bulk', 'cubic', 1),
    ('bulk', 'cubic', 3),
    ('grain boundaries', 'sphere', 1),
    ('grain edges', 'sphere', 1),
    ('grain corners', 'sphere', 1),
])
def test_nucleation_barrier_energy(site, shape, ar):
    '''
    Rcrit, Gcrit and the Zeldovich factor have to follow from the energy of the nucleus
        G = area * gamma - volume * dG,    Z = sqrt(-G''(n) / (2*pi*kB*T)) for n atoms
    '''
    T, dG, gamma, Vm = 700, 2e8, 0.1, 1e-5
    prec = PrecipitateParameters('phase')
    prec.gamma = gamma
    prec.volume.setVolume(Vm, 'VM', 4)
    prec.shapeFactor.setPrecipitateShape(shape, ar)
    prec.nucleation.gbEnergy = 0.1
    prec.nucleation.setNucleationType(site)

    # Volume and surface energy of a nucleus with (equivalent) radius of 1
    if prec.nucleation.isGrainBoundaryNucleation:
        volume = prec.nucleation.volumeFactor
        surface = prec.nucleation.areaFactor * gamma - prec.nucleation.gbRemoval * prec.nucleation.gbEnergy
    else:
        volume = 4*np.pi/3
        if shape == 'cubic':
            side = (volume / ar)**(1/3)
            surface = (2 + 4*ar) * side**2 * gamma
        else:
            surface = gamma * (4*np.pi if shape == 'sphere' else _ellipsoidArea(shape, ar))

    Va = Vm / AVOGADROS_NUMBER
    def energy(n):
        r = (n * Va / volume)**(1/3)
        return surface * r**2 - volume * dG * r**3

    Rcrit, Gcrit = nucleationBarrier(dG, prec, ar)
    Z = zeldovich(T, Rcrit, prec, ar)
    assert Rcrit > 0 and Gcrit > 0 and Z > 0

    n = volume * Rcrit**3 / Va
    dn = 1e-3 * n
    assert_allclose(Gcrit, energy(n), rtol=1e-5)
    assert_allclose(energy(n + dn), energy(n - dn), rtol=1e-5)     # top of the barrier
    curvature = (energy(n + dn) - 2*energy(n) + energy(n - dn)) / dn**2
    assert_allclose(Z, np.sqrt(-curvature / (2*np.pi*BOLTZMANN_CONSTANT*T)), rtol=1e-4)

def test_nucleation_barrier_arrays():
    '''
    Arrays give the same values as single inputs, also when there is no driving force for some of them
    '''
    prec = PrecipitateParameters('phase')
    prec.gamma = 0.1
    prec.volume.setVolume(1e-5, 'VM', 4)
    prec.shapeFactor.setPrecipitateShape('needle', 1)
    dG, ar, T = np.array([-1e8, 2e8, 3e8]), np.array([1, 5, 2]), np.array([700, 700, 800])

    Rcrit, Gcrit = nucleationBarrier(dG, prec, ar)
    Z = zeldovich(T, Rcrit, prec, ar)
    assert Rcrit[0] == 0 and Gcrit[0] == 0 and Z[0] == 0
    for i in [1, 2]:
        R, G = nucleationBarrier(dG[i], prec, ar[i])
        assert_allclose([Rcrit[i], Gcrit[i], Z[i]], [R, G, zeldovich(T[i], R, prec, ar[i])])

def test_steady_state_uses_aspect_ratio():
    '''
    The aspect ratio has to reach the driving force, the barrier and the Zeldovich factor
    '''
    class Thermo:
        numElements = 2
        def getDrivingForce(self, x, T, precPhase, removeCache):
            return np.array([2000.]), np.array([0.25])

    matrix = MatrixParameters('A')
    prec = PrecipitateParameters('phase')
    prec.gamma = 0.1
    prec.volume.setVolume(1e-5, 'VM', 4)
    prec.shapeFactor.setPrecipitateShape('needle', 5)
    beta = lambda therm, x, T, Rcrit, matrix, precipitate, removeCache: np.array([1.])

    result = computeSteadyStateNucleation(Thermo(), 0.01, 700, prec, matrix, betaFunc=beta, aspectRatio=5)
    # Surface area of the needle over that of the sphere with the same volume
    f = _ellipsoidArea('needle', 5) / (4*np.pi)
    Rcrit = 2 * f * 0.1 / 2e8
    assert_allclose(result.Rcrit, Rcrit, rtol=1e-6)
    assert_allclose(result.Gcrit, 4*np.pi/3 * f * 0.1 * Rcrit**2, rtol=1e-6)
    Z = 1e-5 / AVOGADROS_NUMBER / (2*np.pi*Rcrit**2) * np.sqrt(f * 0.1 / (BOLTZMANN_CONSTANT*700))
    assert_allclose(result.Z, Z, rtol=1e-6)

@pytest.mark.parametrize('site', ['grain boundaries', 'grain edges', 'grain corners'])
def test_nucleation_barrier_max_ratio(site):
    '''
    At the largest ratio of the energies there is no nucleus, so this has to raise ValueError
    '''
    prec = PrecipitateParameters('phase')
    prec.gamma = 0.1
    prec.nucleation.setNucleationType(site)
    prec.nucleation.gbEnergy = 2 * 0.1 * prec.nucleation.description.maxRatio
    with pytest.raises(ValueError):
        prec.nucleation.volumeFactor
