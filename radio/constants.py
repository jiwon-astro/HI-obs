import astropy.constants as const
from astropy.coordinates import Angle, EarthLocation
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent # radio module

# astrophysical constants
f0 = 1420.40575177 # rest frame frequency of HI [MHz]
c  = 299792.458    # lightspeed [km/s]

# Telescope
BEAM_SIZE = 40.0 # HPBW of the TTRT horn [deg] (approximate: measure it with the Sun, winter2027/05_beam_sun_scan.ipynb)

# Location (NYSC, Goheung) -- approximate; replace with a GPS reading on site
obs_lat_s, obs_lon_s = "34d33m00s", "127d27m00s"
obs_height = 50 # [m]
obs_lat, obs_lon = Angle(obs_lat_s), Angle(obs_lon_s)
observatory = EarthLocation.from_geodetic(lat=obs_lat, lon=obs_lon, height=obs_height)

# Catalog paths
CATALOG_DIR = PACKAGE_DIR.parent / "data" / "catalog"
DEFAULT_STAR_CAT = CATALOG_DIR / "hip1.csv"
DEFAULT_RADIO_CAT = CATALOG_DIR / "3cr_vizier_clean.csv"

# sigma clipping
N_SIG = 3. 

# SDR acquisition setting
N_DAQ = 2**18
N_FFT = 2**10 
fc_def   = 1420.2e6 # center frequency [Hz]
fs_def   = 3e6      # sampling rate [Hz] (maximum 3MHz)
gain_def = 50