import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voi_agentbench.cases import CASES
from voi_agentbench.providers import build_prompt

print(build_prompt(CASES[0]))
