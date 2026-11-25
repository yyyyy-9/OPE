"""Run from any directory after installing ope-optics. No GPU required."""
import json
from pathlib import Path
from ope_optics.examples import inverse_demo

if __name__=='__main__':
    result=inverse_demo()
    target=Path('phase_fit_result.json')
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Saved',target.resolve())
