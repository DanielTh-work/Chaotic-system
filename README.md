

## Install and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q

python main.py encrypt input.png encrypted.png
python main.py decrypt encrypted.png recovered.png
```


