"""Download a public mirror of the ULB/Worldline credit-card benchmark."""
import requests
import pandas as pd
import hashlib
from src.config import location

URL = 'https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv'
SHA256 = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'


def main():
    destination = location('data/raw/creditcard.csv')
    if destination.exists():
        with destination.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != SHA256:
                raise ValueError('Existing CSV checksum does not match the verified dataset')
        print(f'Already present: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.partial')
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with temporary.open('wb') as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                handle.write(chunk)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
        temporary.unlink(missing_ok=True)
        raise ValueError('Downloaded dataset checksum does not match the verified CSV')
    frame = pd.read_csv(temporary)
    expected = {'Time', 'Amount', 'Class'} | {f'V{i}' for i in range(1, 29)}
    if set(frame.columns) != expected or len(frame) != 284807:
        temporary.unlink(missing_ok=True)
        raise ValueError(f'Unexpected mirror data: {len(frame)} rows, {list(frame.columns)}')
    temporary.rename(destination)
    print(f'Saved {len(frame)} rows to {destination}')


if __name__ == '__main__':
    main()
