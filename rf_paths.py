"""Local paths of this release. Set the environment variables (or edit the defaults below).

  RF_DATA      datasets root   (default: ./data)
  RF_RESULTS   weights root, laid out like the Zenodo archive (default: ./results)
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("RF_DATA", os.path.join(_HERE, "data"))
RESULTS_ROOT = os.environ.get("RF_RESULTS", os.path.join(_HERE, "results"))


def P(*parts):
    return os.path.join(*parts)
