"""Import frozen M4 coefficients from the completed research fit; never reselect on 2025."""
import argparse
import json
from pathlib import Path
from .racoon_feature_gen import HERE, FINAL_FEATURES, read_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE.parents[2] / 'research_local/results/residual_macro_ridge/selected_params.json')
    args = parser.parse_args()
    p = json.loads(args.source.read_text())
    if p.get('model') != 'M4_residual_rates' or p.get('features') != FINAL_FEATURES or float(p['lambda']) != 1:
        raise ValueError('Source is not the selected M4 model')
    out = HERE / 'params.json'
    if out.exists():
        if json.loads(out.read_text()) != p:
            raise FileExistsError('Refusing to replace frozen parameters')
    else:
        out.write_text(json.dumps(p, indent=2)+'\n')
    read_params()
    print('Frozen parameters:', out)
    print('Imported prior fit; no training or model selection performed.')


if __name__ == '__main__':
    main()
