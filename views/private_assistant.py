"""Private AI Assistant page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from private_assistant import render

render()
