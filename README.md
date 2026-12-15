## Flexible Task Computation with RNNs:

### Example: a model learning to share a single oscillatory motif with a cylindrical geometry 

<p align="center">
  <img src="assets/cylinder_red_blue_fading_trails.gif" width="400">
  <img src="assets/cyclinder_input_interp_rotating.gif" width="400">
</p>



### Imports from any directory

Install once in the Python environment used by your scripts and notebooks:

```bash
python -m pip install -e /Users/blueslimr2000/Desktop/Rnns2/Rnns/attractor_recycling_rnns
```

In Jupyter, use `%pip install -e /Users/blueslimr2000/Desktop/Rnns2/Rnns/attractor_recycling_rnns`
and restart the kernel. Imports now work regardless of the working directory:

```python
from rnn import RNN, run_rnn
from Tasks.cycling import Cycling
from FixPointSearch.fpFinder import FixedPointFinder
from TrainingDynamics.TrainingDynamicsAnalyzer import DynamicsAnalyzer
```

Use the full module path for nested modules (`Tasks.cycling`, not `cycling`).
No `sys.path` edits are needed. Editable installation uses your working files;
source edits require no reinstall (reload imported modules or restart Python).
Install separately in each Python environment you use.
New modules within the package folders are available directly. If you add a new
root-level module or package folder, update `pyproject.toml` and reinstall.

The notebook convenience helper is `from notebook_setup import *`.
Use `notebook_setup` in notebooks and scripts; `setup.py` is only for packaging.
Relative paths for data and saved models still use the working directory.
