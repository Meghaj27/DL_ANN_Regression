"""Flask app for the supplied annregression.pkl (Keras Dense regression).
Set FEATURE_NAMES, TARGET_NAME and TARGET_UNIT using your training notebook.
Enter features after applying the original training preprocessing. If the
training target was scaled, implement inverse_transform_target below.
The original saved weights are used directly, without executing pickle code.
"""
from pathlib import Path
import io
import json
import os
import pickletools
import zipfile

import h5py
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
MODEL_PATH = Path(__file__).resolve().with_name('annregression.pkl')
FEATURE_NAMES = [f'Feature {i}' for i in range(1, 8)]
TARGET_NAME = 'Predicted value'
TARGET_UNIT = ''  # e.g. 'INR' or 'kg' if verified in your training notebook
LAYERS = (7, 6, 5, 6, 5, 1)


def load_weights(path):
    """Read the embedded Keras archive and validate the supported architecture."""
    with path.open('rb') as f:
        archive = next((arg for _, arg, _ in pickletools.genops(f)
                        if isinstance(arg, bytes) and arg.startswith(b'PK\x03\x04')), None)
    if archive is None:
        raise ValueError('Expected a pickled Keras model containing a Keras archive.')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        config = json.loads(z.read('config.json'))
        layers = config['config']['layers']
        if (config['class_name'] != 'Sequential' or
            layers[0]['class_name'] != 'InputLayer' or
            layers[0]['config']['batch_shape'][-1] != LAYERS[0] or
            [(l['class_name'], l['config'].get('units'), l['config'].get('activation'),
              l['config'].get('use_bias')) for l in layers[1:]] !=
            [('Dense', n, 'relu' if i < 4 else 'linear', True)
             for i, n in enumerate(LAYERS[1:])]):
            raise ValueError('Unexpected architecture; use the supplied annregression.pkl.')
        with h5py.File(io.BytesIO(z.read('model.weights.h5')), 'r') as h:
            weights = []
            for i, (n_in, n_out) in enumerate(zip(LAYERS, LAYERS[1:])):
                name = 'dense' if i == 0 else f'dense_{i}'
                w = np.asarray(h[f'layers/{name}/vars/0'], dtype=np.float32)
                b = np.asarray(h[f'layers/{name}/vars/1'], dtype=np.float32)
                if w.shape != (n_in, n_out) or b.shape != (n_out,) or not np.isfinite(w).all() or not np.isfinite(b).all():
                    raise ValueError('Invalid model weights.')
                weights.append((w, b))
    return tuple(weights)


WEIGHTS = load_weights(MODEL_PATH)


def inverse_transform_target(value):
    # Replace with your original target scaler's inverse_transform if necessary.
    return value


def predict(values):
    if len(values) != LAYERS[0]:
        raise ValueError('Enter exactly seven numerical inputs.')
    with np.errstate(over='raise', invalid='raise'):
        x = np.asarray(values, dtype=np.float32).reshape(1, LAYERS[0])
        if not np.isfinite(x).all():
            raise ValueError('Every feature must be a finite number.')
        for i, (w, b) in enumerate(WEIGHTS):
            x = x @ w + b
            if i < len(WEIGHTS) - 1:
                x = np.maximum(x, 0)
        result = float(inverse_transform_target(float(x.item())))
    if not np.isfinite(result):
        raise ValueError('Prediction is not finite. Check your inputs.')
    return result


# Decorative neural-network diagram based on the real layer sizes.
NODES = [[(22 + i * 67, 75 + (j - (n-1)/2) * 17) for j in range(n)]
         for i, n in enumerate(LAYERS)]
EDGES = [(x1, y1, x2, y2) for a, b in zip(NODES, NODES[1:])
         for x1, y1 in a for x2, y2 in b]

HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#101b27">
<title>Neural Forecast | ANN Regression</title>
<style>
:root{color-scheme:dark;--bg:#0a1420;--panel:#122332;--line:#294052;--text:#f3f9ff;--muted:#a6b9cb;--mint:#69efc4;--blue:#86b7ff;--gold:#ffc985}
*{box-sizing:border-box}html{min-width:280px}body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 0% 0%,#123a3d 0,transparent 45%),radial-gradient(ellipse at 100% 15%,#253452 0,transparent 50%),var(--bg);font-family:Inter,'Segoe UI',system-ui,sans-serif;color:var(--text);line-height:1.5}body:before{content:'';position:fixed;inset:0;pointer-events:none;background:linear-gradient(#b2d3e507 1px,transparent 1px),linear-gradient(90deg,#b2d3e507 1px,transparent 1px);background-size:42px 42px;mask-image:linear-gradient(black,transparent)}.shell{max-width:1160px;margin:auto;padding:25px 24px 35px;position:relative}.nav{display:flex;justify-content:space-between;align-items:center;gap:12px;border-bottom:1px solid var(--line);padding-bottom:19px}.brand{display:flex;align-items:center;gap:11px;font-size:20px;font-weight:800;letter-spacing:-.04em}.logo{display:grid;place-items:center;width:43px;height:43px;border:1px solid #69efc477;border-radius:14px;background:#69efc412;color:var
