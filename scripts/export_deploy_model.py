"""Export the verified local champion for a lightweight API deployment."""
import json
import shutil
from src.config import config, location


def main():
    cfg = config()
    source = location(cfg['artifacts_dir'])
    manifest = json.loads((source / 'champion.json').read_text())
    destination = location('deployment/model')
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / 'champion.joblib', destination / 'champion.joblib')
    public_manifest = {key: manifest[key] for key in ['model', 'threshold', 'model_version', 'dataset_sha256']}
    public_manifest['exported_from_registry'] = True
    (destination / 'champion.json').write_text(json.dumps(public_manifest, indent=2) + '\n')
    print(f'Exported {public_manifest["model"]} version {public_manifest["model_version"]} to {destination}')


if __name__ == '__main__':
    main()
