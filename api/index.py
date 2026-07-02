import sys
import os

# Add parent directory to path to locate main.py in the root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
