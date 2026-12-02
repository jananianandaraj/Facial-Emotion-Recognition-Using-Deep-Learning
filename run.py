python app.pyimport subprocess
import sys
import os

app_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "app.py"
)

subprocess.run([
    sys.executable,
    "-m",
    "streamlit",
    "run",
    app_path
])
