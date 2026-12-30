# Cadence

Rule-based instrumental song renderer. Runs on the CPU with NumPy only: no downloads, no vocals.

```bash
pip install -r requirements.txt
python cadence.py song.json -o song.wav --seed 7
```

The tempo comes from "NN BPM" in `style`; words such as "sad" or "minor" select a minor key. Section tags in `lyrics` set the structure, and repeated sections reuse their melody. MIT licensed.
