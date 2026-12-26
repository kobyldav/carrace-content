"""Cut the maps of the circuits in more_circuits.py; same usage as pack_map.py."""
import pack_map
from more_circuits import MORE

pack_map.REAL = MORE

if __name__ == "__main__":
    pack_map.main()
