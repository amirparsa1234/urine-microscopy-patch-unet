"""Exercise the notebook's tiling code without TensorFlow or clinical data."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

book = json.loads(Path(__file__).with_name('patch_unet.ipynb').read_text(encoding='utf8'))
source = ''.join(book['cells'][-3]['source'])
tree = ast.parse(source)
tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in {'tile_starts','predict_full_image'}]
SCALE, IMG_SHAPE, OVERLAP = 1, (256, 256), 64
exec(compile(tree, 'notebook', 'exec'))
model = SimpleNamespace(predict=lambda batch, verbose: np.ones_like(batch))
for shape in [(125, 100), (256, 256), (448, 640), (517, 731)]:
    tiff = SimpleNamespace(imread=lambda path: np.zeros(shape, dtype=np.uint16))
    out = predict_full_image(model, 'synthetic')
    assert out.shape == (*shape, 1) and np.all(out == 1), shape
print('All four coverage checks passed.')
