"""Lab 13: user's ratchet (floor = price of the latest ladder sale) — runs lab12 in ratchet-only mode."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.argv = [sys.argv[0], "ratchet_only"]
import lab12
lab12.main()
