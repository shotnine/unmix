# Engine tests

1. Put MDX-Net models in `<dir>/models/` (UVR-MDX-NET-Inst_HQ_3.onnx and kuielab_a_bass.onnx).
2. Make references with Python (onnx, onnxruntime, numpy, torch) and a UVR checkout:

       python ref-scripts/netref.py <dir>/models/UVR-MDX-NET-Inst_HQ_3.onnx <dir>/ref/hq3
       python ref-scripts/netref.py <dir>/models/kuielab_a_bass.onnx <dir>/ref/bass
       python ref-scripts/dspref.py <UVR checkout> <dir>/ref

3. `swift run -c release unmix-dev <dir>`
