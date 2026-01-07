#!/usr/bin/env python3
import subprocess
import sys
import os

# Change to the project directory
os.chdir(r'e:\C Backup\Desktop\CFA')

# Run the Flask app
subprocess.run([sys.executable, '.vscode/main.py'])
